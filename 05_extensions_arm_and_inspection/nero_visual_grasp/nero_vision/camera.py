import time
import ctypes
from contextlib import contextmanager
import cv2
import numpy as np
import pyorbbecsdk as ob

import os
SERIAL = os.environ["NERO_CAMERA_SERIAL"]


def read_buffer(frame):
    raw = np.asarray(frame.get_data())

    # 兼容旧版 SDK 的零步长缓冲区问题
    if 0 in raw.strides and raw.size > 1:
        return np.frombuffer(
            ctypes.string_at(raw.ctypes.data, raw.nbytes),
            dtype=np.uint8
        ).copy()

    return np.frombuffer(
        raw.tobytes(), dtype=np.uint8
    )


def color_to_bgr(frame):
    data = read_buffer(frame)
    h, w = frame.get_height(), frame.get_width()
    fmt = frame.get_format()

    if fmt == ob.OBFormat.MJPG:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    if fmt == ob.OBFormat.RGB:
        return cv2.cvtColor(
            data.reshape(h, w, 3), cv2.COLOR_RGB2BGR
        )

    if fmt == ob.OBFormat.BGR:
        return data.reshape(h, w, 3)

    if fmt == ob.OBFormat.YUYV:
        return cv2.cvtColor(
            data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2
        )

    raise RuntimeError(f"Unsupported format: {fmt}")


@contextmanager
def open_rgbd(*, match_raw_rgb=False):
    ctx = ob.Context()
    devices = ctx.query_devices()
    device = devices.get_device_by_serial_number(SERIAL)

    pipeline = ob.Pipeline(device)
    config = ob.Config()

    for sensor in (
        ob.OBSensorType.COLOR_SENSOR,
        ob.OBSensorType.DEPTH_SENSOR,
    ):
        profiles = pipeline.get_stream_profile_list(sensor)
        config.enable_stream(
            profiles.get_default_video_stream_profile()
        )

    align = ob.AlignFilter(
        align_to_stream=ob.OBStreamType.COLOR_STREAM
    )
    if match_raw_rgb:
        # The default D2C target is rectified; this mode matches the displayed raw RGB.
        align.set_config_value("TargetDistortion", 1.0)
        if align.get_config_value("TargetDistortion") != 1.0:
            raise RuntimeError("无法将深度对齐到原始 RGB 像素网格")

    pipeline.start(config)
    try:
        pipeline.enable_frame_sync()
        yield pipeline, align
    finally:
        pipeline.stop()


def read_rgbd(pipeline, align):
    frames = pipeline.wait_for_frames(100)
    if frames is None:
        return None
    color = frames.get_color_frame()
    if color is None:
        return None

    # Decode RGB before aligning the depth frameset.
    rgb = color_to_bgr(color)
    if rgb is None:
        return None
    aligned = align.process(frames)
    if aligned is None:
        return None
    frame_set = aligned.as_frame_set()
    if frame_set is None:
        return None
    depth = frame_set.get_depth_frame()
    if depth is None:
        return None

    raw = read_buffer(depth).view(np.uint16).reshape(depth.get_height(), depth.get_width())
    scale = float(depth.get_depth_scale())
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("无效的深度比例")
    depth_mm = raw.astype(np.float32) * scale
    depth_mm[raw == 65535] = 0
    if depth_mm.shape != rgb.shape[:2]:
        return None
    return color, rgb, depth_mm


def depth_preview(depth_mm):
    view = cv2.applyColorMap(
        np.clip(depth_mm / 2000 * 255, 0, 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )
    view[depth_mm == 0] = 0
    return view


def main():
    with open_rgbd() as (pipeline, align):
        print(pipeline.get_camera_param().rgb_intrinsic)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            frame = read_rgbd(pipeline, align)
            if frame is None:
                continue
            _, rgb, depth_mm = frame
            if not cv2.imwrite("rgb.jpg", rgb):
                raise RuntimeError("RGB save failed")
            if not cv2.imwrite("depth.jpg", depth_preview(depth_mm)):
                raise RuntimeError("Depth save failed")
            np.save("depth_mm.npy", depth_mm)
            print("RGB-D SUCCESS")
            print("RGB:", rgb.shape)
            print("Depth:", depth_mm.shape)
            return
        raise RuntimeError("No valid RGB-D pair")


if __name__ == "__main__":
    main()
