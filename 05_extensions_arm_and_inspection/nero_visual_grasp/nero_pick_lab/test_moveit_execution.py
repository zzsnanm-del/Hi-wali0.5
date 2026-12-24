#!/usr/bin/env python3

import argparse
import copy
import json
import numpy as np
import rclpy

from moveit_msgs.srv import GetMotionPlan

from moveit_plan_node import (
    Planner,
    position,
    quaternion,
    orientation_error,
)

from nero_client import NeroClient
from dds_transport import configure_local_rgbd


class ExecutionTest(Planner):

    def __init__(self, color):
        super().__init__(color)
        self.planned_trajectory = None
        self.planned_target = None

    def call(self, client, request, timeout=20):

        if isinstance(request, GetMotionPlan.Request):
            self.planned_target = copy.deepcopy(self.target)

        response = super().call(
            client, request, timeout
        )

        if isinstance(request, GetMotionPlan.Request):

            result = response.motion_plan_response

            if result.error_code.val == 1:
                self.planned_trajectory = (
                    result.trajectory.joint_trajectory
                )

        return response


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--color",
        choices=["red", "green", "blue"],
        default="red"
    )

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    configure_local_rgbd()
    rclpy.init()

    node = ExecutionTest(args.color)

    try:

        node.plan()

        jt = node.planned_trajectory

        if jt is None or not jt.points:
            raise RuntimeError("Missing planned trajectory")

        points = []

        for point in jt.points:

            points.append({
                "positions": list(point.positions),
                "velocities": list(point.velocities),
                "accelerations": list(point.accelerations),
                "effort": list(point.effort),
                "time_s": (
                    point.time_from_start.sec
                    + point.time_from_start.nanosec / 1e9
                ),
            })

        print("\n===== External trajectory =====")
        print("Points:", len(points))
        print("Duration:", points[-1]["time_s"])

        if not args.execute:
            print("Planning only. Use --execute to run.")
            return

        # Confirm that the visual target is still fresh
        # and has not changed substantially.
        node.wait_until(node.fresh_target)

        old = node.planned_target.pose
        new = node.target.pose

        target_shift = np.linalg.norm(
            position(old) - position(new)
        )

        target_rotation = orientation_error(
            quaternion(old), quaternion(new)
        )

        if target_shift > 0.003 or target_rotation > 1:
            raise RuntimeError("Visual target changed; replan")

        with NeroClient() as robot:

            status = robot.status()

            if status["state"] != "IDLE":
                raise RuntimeError("MuJoCo is not idle")

            print("\n===== Executing in MuJoCo =====")

            result = robot.follow_trajectory(
                list(jt.joint_names),
                points,
                timeout=90
            )

            print(json.dumps(
                result, indent=2, ensure_ascii=False
            ))

            if not result["success"]:
                raise RuntimeError("Trajectory execution failed")

            status = robot.status()

            print("\n===== Actual TCP =====")
            print(json.dumps(
                status["tcp_pose"], indent=2
            ))

            print("\nPASS: MuJoCo trajectory execution")

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
