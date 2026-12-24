"""Go2 LightNav-0.5 Follow（人员跟随）入口。（含耗时探针）

Provenance: recovered from historical session archived (2026-12-17 Jetson ~/robot_ws/lightnav-0.5/main.py);
default --url sanitized to LIGHTNAV_WS_URL environment variable (fallback ws://127.0.0.1:8050).
"""
import argparse
import json
import os
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from threading import Event, Lock, Thread
from time import monotonic_ns

from client import replies

PROF_LOG = os.environ.get("LIGHTNAV_PROF_LOG", "/tmp/ln05_prof.log")
DEFAULT_WS_URL = os.environ.get("LIGHTNAV_WS_URL", "ws://127.0.0.1:8050")


def _wifi_brief():
    try:
        out = subprocess.check_output(["iw", "dev", "wlan0", "link"], text=True, timeout=0.3)
        bssid = sig = tx = "?"
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Connected to "):
                bssid = s.split()[2]
            elif s.startswith("signal:"):
                sig = s.split(":", 1)[1].strip()
            elif s.startswith("tx bitrate:"):
                tx = s.split(":", 1)[1].strip().split()[0] + "M"
        return f"ap={bssid} sig={sig} tx={tx}"
    except Exception:
        return "wifi=?"


def _prof(line):
    try:
        with open(PROF_LOG, "a") as fp:
            ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            fp.write(f"{ts} {line}\n")
    except OSError:
        pass


def submit_mpc(buf, update, row):
    reply = row["data"]
    points = reply["actions"]["actions"]
    sample = buf.at(row["capture_mono_ns"])
    pose = sample[0] if sample else None
    if reply["stop"]:
        reason = "wait"
        update(row["seq"], None, None, row["capture_mono_ns"])
    elif pose is None:
        reason = "missing_state"
        update(row["seq"], [], None, row["capture_mono_ns"])
    else:
        reason = "mpc"
        update(row["seq"], points, pose, row["capture_mono_ns"])
    return dict(reason=reason, capture_pose=pose, error_code=sample[1].error_code if sample else None)


def stream_web(args):
    from camera import shared_frames
    from official_mpc import controller
    from state import states

    instruction = json.loads(sys.stdin.readline())
    lock = Lock()
    stop_event = Event()
    _prof(f"START inst={instruction!r} {_wifi_brief()}")

    def watch_stdin():
        for line in sys.stdin:
            if line.strip().lower() == "stop":
                _prof("STDIN_STOP")
                break
        stop_event.set()

    Thread(target=watch_stdin, daemon=True).start()

    def send(**data):
        with lock:
            sys.stdout.write(json.dumps(data, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    def command(seq, vw, output, error):
        send(kind="speed", seq=seq, mpc=vw, adapter=output, error=error)

    stream = replies(args.url, instruction, None, timeout=8, source=shared_frames, stop_event=stop_event)
    prev_done = monotonic_ns()
    n = 0
    try:
        with states(args.odom_topic) as buf, closing(stream), controller(buf, command, dry_run=args.dry_run) as update:
            for row in stream:
                if stop_event.is_set():
                    break
                n += 1
                t_m0 = monotonic_ns()
                info = submit_mpc(buf, update, row)
                t_m1 = monotonic_ns()
                reply = row["data"]
                pointing = reply.get("pointing") or {}
                send(
                    kind="frame",
                    seq=row["seq"],
                    frame_id=row["frame_id"],
                    status=info["reason"],
                    code=info["error_code"],
                    visible=reply.get("visible"),
                    opos_px=pointing.get("opos_px"),
                    apos_px=pointing.get("apos_px"),
                    opos_state=pointing.get("opos_state"),
                    apos_state=pointing.get("apos_state"),
                    points=reply["actions"]["actions"],
                    model=round(reply["latency_ms"]),
                    age=round((row["reply_mono_ns"] - row["capture_mono_ns"]) / 1e6),
                )
                t_s1 = monotonic_ns()
                gap_ms = (t_s1 - prev_done) / 1e6
                prev_done = t_s1
                wait_cam = row.get("wait_cam_ms", 0.0)
                ws_rtt = row.get("roundtrip_ms", 0.0)
                model_ms = float(reply["latency_ms"])
                net_ms = ws_rtt - model_ms
                mpc_ms = (t_m1 - t_m0) / 1e6
                out_ms = (t_s1 - t_m1) / 1e6
                if gap_ms > 350 or wait_cam > 120 or net_ms > 150 or mpc_ms > 40 or out_ms > 80 or n % 50 == 0:
                    row_seq, st = row["seq"], info["reason"]
                    _prof(
                        f"seq={row_seq} gap={gap_ms:.0f}ms wait_cam={wait_cam:.0f}ms "
                        f"net={net_ms:.0f}ms model={model_ms:.0f}ms mpc={mpc_ms:.1f}ms out={out_ms:.1f}ms "
                        f"st={st} {_wifi_brief()}"
                    )
    except Exception as exc:
        _prof(f"EXC {type(exc).__name__}: {exc} {_wifi_brief()}")
        raise
    finally:
        _prof(f"END frames={n} {_wifi_brief()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_WS_URL)
    parser.add_argument("--instruction", default="Follow the person in front of you.")
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--odom-topic", choices=["/utlidar/robot_odom", "/odom"], default="/utlidar/robot_odom")
    parser.add_argument("--web", action="store_true", help="网页控制模式")
    parser.add_argument("--dry-run", action="store_true", help="仅打印速度，不连接真机 SDK")
    args = parser.parse_args()

    if args.web:
        return stream_web(args)

    from official_mpc import controller
    from state import states

    stream = replies(args.url, args.instruction, args.count)
    with states(args.odom_topic) as buf, closing(stream), controller(buf, dry_run=args.dry_run) as update:
        for row in stream:
            info = submit_mpc(buf, update, row)
            row["status"] = info["reason"]
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
