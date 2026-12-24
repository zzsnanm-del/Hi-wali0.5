"""Prepare perspective rig images from the original 706 panorama video.

This performs image reprojection only. Camera trajectories, metric scale, and
scene geometry remain unknown until reconstruction and measurement validation.
"""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np


VIEWS = [("front", 0, 0), ("right", 90, 0), ("back", 180, 0),
         ("left", 270, 0), ("up", 0, 90), ("down", 0, -90)]


def camera_rotation(yaw_deg, pitch_deg):
    """Camera-to-panorama rotation; both frames are right/down/forward."""
    y, p = np.deg2rad([yaw_deg, pitch_deg])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0],
                   [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)],
                   [0, np.sin(p), np.cos(p)]])
    return ry @ rx


def quaternion_wxyz(rotation):
    """Convert an SO(3) matrix to a unit quaternion, including 180 degrees."""
    r = rotation
    if np.trace(r) > 0:
        s = math.sqrt(1 + np.trace(r)) * 2
        q = [.25 * s, (r[2, 1] - r[1, 2]) / s,
             (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + r[i, i] - r[j, j] - r[k, k]) * 2
        xyz = np.zeros(3)
        xyz[i] = .25 * s
        xyz[j] = (r[i, j] + r[j, i]) / s
        xyz[k] = (r[i, k] + r[k, i]) / s
        q = [(r[k, j] - r[j, k]) / s, *xyz]
    q = np.array(q) / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q.tolist()


def projection_maps(width, height, size, yaw, pitch):
    focal = size / 2.0  # 90 degree field of view at image edges
    center = (size - 1) / 2.0
    yy, xx = np.mgrid[:size, :size]
    directions = np.stack([(xx - center) / focal,
                           (yy - center) / focal, np.ones_like(xx)], axis=-1)
    directions = directions @ camera_rotation(yaw, pitch).T
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    longitude = np.arctan2(directions[..., 0], directions[..., 2])
    latitude_down = np.arcsin(np.clip(directions[..., 1], -1, 1))
    map_x = ((longitude / (2 * np.pi) + .5) * width - .5)
    map_y = np.clip((latitude_down / np.pi + .5) * height - .5,
                    0, height - 1)
    return map_x.astype(np.float32), map_y.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing dataset: {args.output}")
    if args.frames < 2 or args.size < 64:
        raise ValueError("At least two frames and size >= 64 are required")
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot decode {args.video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or total < args.frames or width != height * 2:
        raise ValueError("Expected a decodable 2:1 equirectangular panorama video")
    args.output.mkdir(parents=True)
    for name, _, _ in VIEWS:
        (args.output / "images" / name).mkdir(parents=True)
    (args.output / "previews").mkdir()
    maps = {name: projection_maps(width, height, args.size, yaw, pitch)
            for name, yaw, pitch in VIEWS}
    selected = np.rint(np.linspace(total * .04, total * .96, args.frames)).astype(int)
    selected = np.clip(selected, 0, total - 1)
    rig = []
    for name, yaw, pitch in VIEWS:
        sensor = dict(image_prefix=name + "/", camera_model_name="PINHOLE",
                      camera_params=[args.size / 2, args.size / 2,
                                     (args.size - 1) / 2, (args.size - 1) / 2])
        if name == "front":
            sensor["ref_sensor"] = True
        else:
            sensor["cam_from_rig_rotation"] = quaternion_wxyz(camera_rotation(yaw, pitch).T)
            sensor["cam_from_rig_translation"] = [0, 0, 0]
        rig.append(sensor)
    (args.output / "rig_config.json").write_text(json.dumps([dict(cameras=rig)], indent=2))
    frames, contact_rows = [], []
    started = time.monotonic()
    try:
        for ordinal, frame_index in enumerate(selected):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"Decode failed at frame {frame_index}")
            frame_name = f"frame_{int(frame_index):06d}.jpg"
            samples, metrics = [], []
            for name, _, _ in VIEWS:
                mx, my = maps[name]
                view = cv2.remap(image, mx, my, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_WRAP)
                path = args.output / "images" / name / frame_name
                if not cv2.imwrite(str(path), view, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Failed to write {path}")
                gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
                metrics.append(dict(view=name, image=str(path.relative_to(args.output)),
                                    laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                                    dark_fraction=float((gray < 8).mean()),
                                    bright_fraction=float((gray > 247).mean())))
                if ordinal in [0, len(selected) // 2, len(selected) - 1]:
                    thumb = cv2.resize(view, (256, 256))
                    cv2.putText(thumb, f"{name} {frame_index / fps:.1f}s", (8, 23),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                    samples.append(thumb)
            preview = cv2.resize(image, (1280, 640))
            cv2.imwrite(str(args.output / "previews" / frame_name), preview)
            if samples:
                contact_rows.append(np.concatenate(samples, axis=1))
            frames.append(dict(frame_index=int(frame_index), timestamp_s=float(frame_index / fps),
                               file_name=frame_name, views=metrics))
            print(f"PREPARED {ordinal + 1}/{len(selected)} @ {frame_index / fps:.1f}s", flush=True)
    finally:
        cap.release()
    cv2.imwrite(str(args.output / "preview_contact_sheet.jpg"), np.concatenate(contact_rows, axis=0))
    (args.output / "frames.json").write_text(json.dumps(frames, indent=2))
    report = dict(source_video=str(args.video), source_width=width, source_height=height,
                  source_fps=fps, source_frame_count=total, selected_times=len(frames),
                  perspective_images=len(frames) * len(VIEWS), perspective_resolution=args.size,
                  elapsed_s=time.monotonic() - started, camera_model="PINHOLE",
                  horizontal_fov_deg=90, shared_center_per_timestamp=True,
                  camera_trajectory_estimated=False, metric_scale_calibrated=False,
                  masks_generated=False, gpu_used=False,
                  known_limitations=["Bottom device/support region has not been masked.",
                                     "Stitching errors and occlusions need visual review.",
                                     "Pixel sharpness statistics are diagnostic, not geometric accuracy.",
                                     "This is an input pilot, not a reconstructed scene."])
    (args.output / "preprocess_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
