"""Go2 / LightNav-0.5 彩色帧源。
推理帧（640x480@10Hz）经本机 Unix Socket 零阻塞投递；
网页预览流（480x360@10Hz Q58）由独立线程单帧覆盖发送，网慢丢旧帧，绝不阻塞推理。

Provenance: recovered verbatim from historical session archived (2026-12-17 Jetson ~/robot_ws/lightnav-0.5/camera.py).
"""
from dataclasses import dataclass
from pathlib import Path
from select import select
import socket
import struct
import sys
from threading import Condition, Event, Thread
from time import time_ns, monotonic_ns

import cv2
import numpy as np
import pyrealsense2 as rs


@dataclass
class Frame:
    seq: int               # 采集序号，关联推理回包
    frame_id: int          # RealSense 硬件帧号
    capture_ns: int        # 映射到系统时间的采集时刻
    received_ns: int       # 取到帧时的系统时间
    received_mono_ns: int  # 单调时钟，用于延迟与位姿对齐
    jpeg: bytes

    @property
    def capture_mono_ns(self):
        return self.received_mono_ns - (self.received_ns - self.capture_ns)


def raw_frames(step=3):
    """以 30 Hz 采集 D435i，每 step 帧输出一帧原始 BGR numpy 数组及时间戳。"""
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipe.start(cfg)
    try:
        for _ in range(60):
            pipe.wait_for_frames(3000)

        seq, last_id, last_stamp = 0, -step, 0
        while True:
            color = pipe.wait_for_frames(3000).get_color_frame()
            received, mono = time_ns(), monotonic_ns()
            if not color:
                continue
            frame_id = color.get_frame_number()
            if frame_id < last_id:
                raise RuntimeError("相机帧号回退，请重新开始采集")
            if frame_id - last_id < step:
                continue
            if color.get_frame_timestamp_domain() != rs.timestamp_domain.global_time:
                raise RuntimeError("相机未使用 global_time，无法直接与系统时间对齐")
            stamp = round(color.get_timestamp() * 1_000_000)
            if stamp <= last_stamp:
                raise RuntimeError("采集时间戳重复或回退，请检查相机时钟")
            bgr = np.asanyarray(color.get_data()).copy()
            yield seq, frame_id, stamp, received, mono, bgr
            seq += 1
            last_id, last_stamp = frame_id, stamp
    finally:
        pipe.stop()


def frames(step=3, quality=75):
    """独立命令行使用时直接输出推理用 JPEG Frame。"""
    for seq, frame_id, stamp, received, mono, bgr in raw_frames(step=step):
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        yield Frame(seq, frame_id, stamp, received, mono, jpg.tobytes())


# D435i 仅打开一次。10 Hz 推理帧走本机 Unix Socket；预览流走独立非阻塞线程。
SOCK = str(Path(__file__).with_name(".rgb.sock").resolve())
META = struct.Struct("!5Q")


def shared_frames():
    path = Path(SOCK)
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as rx:
        path.unlink(missing_ok=True)
        rx.bind(SOCK)
        path.chmod(0o600)
        rx.settimeout(5)
        try:
            while True:
                buf = rx.recv(256 * 1024)
                yield Frame(*META.unpack_from(buf), buf[META.size:])
        finally:
            path.unlink(missing_ok=True)


def stream_rgb():
    latest = [None]
    cond = Condition()
    done = Event()

    def preview_writer():
        out = sys.stdout.buffer
        while not done.is_set():
            with cond:
                while latest[0] is None and not done.is_set():
                    cond.wait(timeout=0.2)
                item = latest[0]
                latest[0] = None
            if item is None:
                continue
            frame_id, preview_jpg = item
            try:
                out.write(struct.pack("!II", len(preview_jpg), frame_id) + preview_jpg)
                out.flush()
            except (BrokenPipeError, OSError):
                done.set()
                return

    writer = Thread(target=preview_writer, daemon=True)
    writer.start()

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as tx:
            tx.setblocking(False)
            for seq, frame_id, stamp, received, mono, bgr in raw_frames(step=3):
                if done.is_set() or select([sys.stdin], [], [], 0)[0]:
                    break
                # 1. 优先将 640x480 Q75 推理帧发给本机 client.py（零网络阻塞）
                ok_inf, inf_jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok_inf:
                    header = META.pack(seq, frame_id, stamp, received, mono)
                    try:
                        tx.sendto(header + inf_jpg.tobytes(), SOCK)
                    except (FileNotFoundError, ConnectionRefusedError, BlockingIOError):
                        pass

                # 2. 低码率预览帧（480x360 Q58, ~10KB）覆盖写入单槽缓冲，绝不阻塞采集
                small = cv2.resize(bgr, (480, 360), interpolation=cv2.INTER_AREA)
                ok_prev, prev_jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 58])
                if ok_prev:
                    with cond:
                        latest[0] = (frame_id, prev_jpg.tobytes())
                        cond.notify()
    finally:
        done.set()
        with cond:
            cond.notify_all()
        writer.join(timeout=1.5)


if __name__ == "__main__":
    if "--rgb" in sys.argv:
        stream_rgb()
        sys.exit()
    stream = frames()
    try:
        for f in stream:
            if f.seq % 10 == 0:
                age_ms = (f.received_ns - f.capture_ns) / 1e6
                print(
                    f"seq={f.seq} frame={f.frame_id} capture_ns={f.capture_ns} "
                    f"age={age_ms:.1f}ms jpeg={len(f.jpeg)}B",
                    flush=True,
                )
            if f.seq == 30:
                break
    finally:
        stream.close()
