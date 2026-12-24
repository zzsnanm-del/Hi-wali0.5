#!/usr/bin/env python3
"""Run the ROS 2 lab and its live MuJoCo overview with a wrist inset."""
import argparse
import json
import math
import os
from copy import copy
from pathlib import Path

# Use EGL for sensor rendering even if the shell selected GLFW. On the
# lab server, GLFW offscreen drawing grows NVIDIA framebuffer memory.
os.environ["MUJOCO_GL"] = "egl"

import mujoco as mj
import mujoco.viewer

from grasp_node import Lab, asset_path
from ros_interface import CAMERA_HEIGHT, CAMERA_WIDTH, run
from viewer_overlay import ViewerOverlay


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--camera", choices=("overview", "camera_optical"), default="overview")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Simulation speed relative to real time")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")

    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    lab = Lab(config, asset_path(args.model))
    # Keep native viewer inputs and perturbations in a display-only state.
    view_model = copy(lab.m)
    view_data = mj.MjData(view_model)

    def refresh_scene():
        mj.mj_copyData(view_data, view_model, lab.d)
        mj.mj_fwdPosition(view_model, view_data)

    refresh_scene()
    # Bind EGL before the native viewer starts its GLX context on Linux.
    with (
        mj.Renderer(lab.m, width=CAMERA_WIDTH, height=CAMERA_HEIGHT) as sensor_renderer,
        mujoco.viewer.launch_passive(
            view_model, view_data, show_left_ui=False, show_right_ui=False
        ) as viewer,
    ):
        with viewer.lock():
            viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = view_model.camera(args.camera).id
        viewer.sync()
        overlay = ViewerOverlay(viewer, refresh_scene)

        try:
            run(lab, args.output, observer=overlay, sensor_renderer=sensor_renderer, speed=args.speed)
        finally:
            overlay.close()


if __name__ == "__main__":
    main()
