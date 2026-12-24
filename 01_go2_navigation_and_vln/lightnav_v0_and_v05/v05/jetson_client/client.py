"""对齐官方 vln_client 逻辑：会话开始时 reset 一次，推理过程取最新帧直发，不中途主动 reset。（含耗时探针）

Provenance: recovered verbatim from historical session archived (2026-12-17 Jetson ~/robot_ws/lightnav-0.5/client.py).
Deferred hardware/network imports (`camera.frames`, `websockets`) so protocol helpers remain offline-testable.
"""
import base64
import json
import math
from contextlib import closing
from itertools import count as counter
from threading import Condition, Event, Thread
from time import monotonic_ns

DT = 100_000_000  # 10 Hz，由 login 校验


def capture(latest, ready, stop, source):
    def push(item):
        with ready:
            latest[0] = item
            ready.notify_all()

    try:
        with closing(source()) as stream:
            for frame in stream:
                if stop.is_set():
                    break
                push(frame)
    except Exception as exc:
        push(exc)


def request(ws, action, timeout, **data):
    ws.send(json.dumps({"action": action, "data": data}))
    reply = json.loads(ws.recv(timeout=timeout))
    body = reply["data"]
    if reply["action"] != action or body["rc"] != 0:
        raise RuntimeError(body.get("msg", "协议错误"))
    if "seq" in data and body.get("seq") != data["seq"]:
        raise ValueError("回包与发送帧不匹配")
    return body


def replies(url, instruction, count=None, timeout=180, source=None, stop_event=None):
    if (count is not None and count < 1) or not instruction.strip():
        raise ValueError("推理次数必须为正，指令不能为空")
    if source is None:
        from camera import frames as source
    from websockets.sync.client import connect

    with connect(url, compression=None, open_timeout=6, close_timeout=2, max_size=65536) as ws:
        info = request(ws, "login", 6, clientId="go2-d435i")
        if info["task"] != "tracking" or info["horizon"] != 10 or info["waypoint_dt_s"] != 0.1:
            raise ValueError("预期 tracking 任务、10 个路点、0.1 秒间隔")
        request(ws, "reset", 6, camera="pinhole")

        latest, ready, stop = [None], Condition(), Event()
        last_seq = -1

        def take():
            with ready:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return None
                    item = latest[0]
                    if isinstance(item, Exception):
                        raise item
                    if item is not None and item.seq > last_seq:
                        return item
                    if not ready.wait(timeout=0.1):
                        continue

        worker = Thread(target=capture, args=(latest, ready, stop, source), daemon=True)
        worker.start()
        try:
            for i in counter() if count is None else range(count):
                if stop_event is not None and stop_event.is_set():
                    break
                t_wait0 = monotonic_ns()
                f = take()
                if f is None:
                    break
                t_wait1 = monotonic_ns()
                last_seq = f.seq
                if count is not None and i == count - 1:
                    stop.set()
                sent = monotonic_ns()
                jpeg = base64.b64encode(f.jpeg).decode("ascii")
                r = request(ws, "next", timeout, seq=f.seq, instruction=instruction, image=jpeg)
                received = monotonic_ns()
                points = r["actions"]["actions"]
                if len(points) != 10 or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in points):
                    raise ValueError("无效轨迹")
                yield dict(
                    seq=f.seq,
                    frame_id=f.frame_id,
                    capture_ns=f.capture_ns,
                    capture_mono_ns=f.capture_mono_ns,
                    reply_mono_ns=received,
                    wait_cam_ms=round((t_wait1 - t_wait0) / 1e6, 1),
                    roundtrip_ms=round((received - sent) / 1e6, 1),
                    data=r,
                )
        finally:
            stop.set()
            with ready:
                ready.notify_all()
            worker.join(timeout=2)
            try:
                request(ws, "reset", 2)
            except Exception:
                pass
