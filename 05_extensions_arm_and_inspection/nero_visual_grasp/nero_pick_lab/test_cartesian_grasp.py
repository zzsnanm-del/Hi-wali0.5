#!/usr/bin/env python3

import argparse
import copy
import math

import numpy as np
import rclpy

from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import (
    DisplayTrajectory,
    PlanningSceneComponents,
)
from moveit_msgs.srv import (
    GetCartesianPath,
    GetPlanningScene,
    GetPositionFK,
    GetStateValidity,
)

from rclpy.qos import qos_profile_sensor_data
from rclpy.qos import QoSProfile, DurabilityPolicy

from test_moveit_execution import ExecutionTest
from dds_transport import configure_local_rgbd


def xyz(pose):
    p = pose.position
    return np.array([p.x, p.y, p.z])


def quat(pose):
    q = pose.orientation
    return np.array([q.x, q.y, q.z, q.w])


def angle(a, b):
    a = quat(a)
    b = quat(b)
    dot = abs(np.dot(a, b) /
              (np.linalg.norm(a)*np.linalg.norm(b)))
    return math.degrees(
        2*math.acos(np.clip(dot, 0, 1))
    )


def key(msg):
    return (
        msg.header.stamp.sec,
        msg.header.stamp.nanosec
    )


class CartesianTest(ExecutionTest):

    def __init__(self, color):

        super().__init__(color)

        self.grasp_targets = {}

        self.grasp_sub = self.create_subscription(
            PoseStamped,
            f"/nero_lab/target/{color}/grasp_pose",
            self.on_grasp,
            qos_profile_sensor_data
        )

        self.scene_client = self.create_client(
            GetPlanningScene, "/get_planning_scene"
        )

        self.cartesian_client = self.create_client(
            GetCartesianPath, "/compute_cartesian_path"
        )

        self.grasp_fk_client = self.create_client(
            GetPositionFK, "/compute_fk"
        )

        self.validity_client = self.create_client(
            GetStateValidity, "/check_state_validity"
        )

        self.cartesian_display = self.create_publisher(
            DisplayTrajectory,
            "/display_planned_path",
            QoSProfile(
                depth=1,
                durability=DurabilityPolicy.TRANSIENT_LOCAL
            )
        )

    def on_grasp(self, msg):

        self.grasp_targets[key(msg)] = msg

        while len(self.grasp_targets) > 100:
            self.grasp_targets.pop(
                next(iter(self.grasp_targets))
            )

    def fk_pose(self, state):

        req = GetPositionFK.Request()
        req.header.frame_id = "base_link"
        req.fk_link_names = ["tcp_link"]
        req.robot_state = state

        res = self.call(self.grasp_fk_client, req)

        if res.error_code.val != 1:
            raise RuntimeError("FK failed")

        return res.pose_stamped[0].pose

    @staticmethod
    def trajectory_state(state, jt, point):

        result = copy.deepcopy(state)

        mapping = dict(zip(
            result.joint_state.name,
            result.joint_state.position
        ))

        mapping.update(zip(
            jt.joint_names, point.positions
        ))

        result.joint_state.position = [
            mapping[n]
            for n in result.joint_state.name
        ]

        result.joint_state.velocity = []
        result.joint_state.effort = []

        return result

    def run_cartesian(self):

        req = GetPlanningScene.Request()

        req.components.components = (
            PlanningSceneComponents.ROBOT_STATE
            | PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        )

        scene = self.call(
            self.scene_client, req
        ).scene

        ids = {
            obj.id
            for obj in scene.world.collision_objects
        }

        required = {
            "workbench", "obstacle",
            "cube_red", "cube_green", "cube_blue"
        }

        if not required.issubset(ids):
            raise RuntimeError("Planning Scene incomplete")

        # Reuse the previously verified pregrasp planner.
        self.plan()

        jt = self.planned_trajectory

        if jt is None or not jt.points:
            raise RuntimeError("Pregrasp planning failed")

        stamp = key(self.planned_target)

        self.wait_until(
            lambda: stamp in self.grasp_targets
        )

        grasp = self.grasp_targets[stamp]

        if grasp.header.frame_id != "base_link":
            raise RuntimeError("Unexpected target frame")

        # Virtual robot state at the pregrasp endpoint.
        start = self.trajectory_state(
            scene.robot_state, jt, jt.points[-1]
        )

        start_pose = self.fk_pose(start)

        xy_error = float(np.linalg.norm(
            xyz(start_pose)[:2] - xyz(grasp.pose)[:2]
        ))

        rotation_error = angle(
            start_pose, grasp.pose
        )

        print("\n===== Pregrasp endpoint =====")
        print("XYZ:", xyz(start_pose))
        print("XY error (mm):", xy_error * 1000)
        print("Orientation error (deg):", rotation_error)

        if xy_error > 0.005 or rotation_error > 5:
            raise RuntimeError(
                "Pregrasp alignment insufficient"
            )

        # Strict vertical descent from the planned
        # pregrasp endpoint. Keep XY and orientation.
        target = copy.deepcopy(start_pose)
        target.position.z = grasp.pose.position.z

        descent = (
            start_pose.position.z - target.position.z
        )

        if not 0.05 <= descent <= 0.20:
            raise RuntimeError("Unexpected descent distance")

        req = GetCartesianPath.Request()

        req.header.frame_id = "base_link"
        req.start_state = start
        req.group_name = "arm"
        req.link_name = "tcp_link"
        req.waypoints = [target]

        req.max_step = 0.002
        req.jump_threshold = 2.0
        req.avoid_collisions = True

        req.max_velocity_scaling_factor = 0.1
        req.max_acceleration_scaling_factor = 0.1

        if hasattr(req, "revolute_jump_threshold"):
            req.revolute_jump_threshold = 0.10

        print("\n===== Cartesian descent =====")
        print("Distance (mm):", descent * 1000)

        res = self.call(
            self.cartesian_client, req
        )

        print("Error code:", res.error_code.val)
        print("Path fraction:", res.fraction)

        path = res.solution.joint_trajectory

        print("Trajectory points:", len(path.points))

        if res.error_code.val != 1:
            raise RuntimeError("Cartesian planning failed")

        if not path.points:
            raise RuntimeError("Empty trajectory")

        last = self.trajectory_state(
            start, path, path.points[-1]
        )

        end_pose = self.fk_pose(last)

        print("Reached XYZ:", xyz(end_pose))

        if res.fraction < 0.999999:
            raise RuntimeError(
                "Incomplete Cartesian path. Do not execute."
            )

        max_jump = 0.0
        max_xy_drift = 0.0
        max_rotation = 0.0

        previous = None
        times = []

        for point in path.points:

            q = np.asarray(point.positions)

            if previous is not None:
                max_jump = max(
                    max_jump,
                    float(np.max(np.abs(q-previous)))
                )

            previous = q

            times.append(
                point.time_from_start.sec
                + point.time_from_start.nanosec/1e9
            )

            state = self.trajectory_state(
                start, path, point
            )

            pose = self.fk_pose(state)

            max_xy_drift = max(
                max_xy_drift,
                float(np.linalg.norm(
                    xyz(pose)[:2] - xyz(start_pose)[:2]
                ))
            )

            max_rotation = max(
                max_rotation,
                angle(pose, start_pose)
            )

            check = GetStateValidity.Request()
            check.robot_state = state
            check.group_name = ""

            if not self.call(
                self.validity_client, check
            ).valid:
                raise RuntimeError(
                    "Invalid Cartesian waypoint"
                )

        end_error = float(np.linalg.norm(
            xyz(end_pose) - xyz(target)
        ))

        print("\n===== Cartesian trajectory validation =====")
        print("Max joint jump (rad):", max_jump)
        print("Max XY drift (mm):", max_xy_drift * 1000)
        print("Max rotation drift (deg):", max_rotation)
        print("Endpoint error (mm):", end_error * 1000)
        print("Trajectory duration (s):", times[-1])

        if (
            max_jump > 0.10
            or max_xy_drift > 0.003
            or max_rotation > 3
            or end_error > 0.003
            or times[-1] <= 0
            or any(
                b <= a for a, b in zip(times, times[1:])
            )
        ):
            raise RuntimeError(
                "Cartesian trajectory validation failed"
            )

        display = DisplayTrajectory()
        display.trajectory_start = start
        display.trajectory = [res.solution]

        self.cartesian_display.publish(display)

        print("\nPASS: Cartesian descent planning")
        print("No physical execution requested")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--color",
        choices=["red", "green", "blue"],
        default="red"
    )

    args = parser.parse_args()

    configure_local_rgbd()
    rclpy.init()

    node = CartesianTest(args.color)

    try:
        node.run_cartesian()
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
