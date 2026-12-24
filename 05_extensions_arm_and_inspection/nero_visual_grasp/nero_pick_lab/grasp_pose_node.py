#!/usr/bin/env python3
"""NERO visual grasp pose generator.

Input: OpenCV RGB-D object center.
Output: TCP and link7 target poses in base_link.
No robot motion commands.
"""

import json
import time
from pathlib import Path

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped


ROOT = Path(__file__).resolve().parent

INPUT_TOPIC = "/nero_lab/vision/detections"
OUTPUT_FRAME = "base_link"

MAX_AGE_SEC = 0.8

# Verified from the current MuJoCo model.
# Rotation of base_link relative to world.
R_WORLD_BASE = np.diag([-1.0, -1.0, 1.0])
P_WORLD_BASE = np.array([0.0, 0.0, 0.0])

# Verified TCP position relative to link7.
# TCP local orientation is identity.
TCP_OFFSET = np.array([0.157, 0.0, -0.0235])

GRASP_OFFSET = np.array([0.0, 0.0, 0.006])


def down_rotation(yaw, tilt=-0.27):
    """Same grasp orientation as grasp_node.py."""

    z = np.array([
        np.sin(yaw),
        -np.cos(yaw),
        0.0
    ])

    x = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)

    return np.column_stack([
        np.cos(tilt) * x + np.sin(tilt) * y,
        -np.sin(tilt) * x + np.cos(tilt) * y,
        z
    ])


def matrix_to_quaternion(R):
    """Rotation matrix -> normalized ROS quaternion xyzw."""

    trace = np.trace(R)

    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0

        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s

    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(
            1.0 + R[0, 0] - R[1, 1] - R[2, 2]
        ) * 2.0

        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s

    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(
            1.0 + R[1, 1] - R[0, 0] - R[2, 2]
        ) * 2.0

        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s

    else:
        s = np.sqrt(
            1.0 + R[2, 2] - R[0, 0] - R[1, 1]
        ) * 2.0

        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    q = np.array([qx, qy, qz, qw])
    q /= np.linalg.norm(q)

    # Canonical quaternion sign.
    if q[3] < 0:
        q = -q

    return q


def world_to_base(position, rotation):
    """Convert a complete world pose into base_link."""

    p_base = R_WORLD_BASE.T @ (
        position - P_WORLD_BASE
    )

    R_base = R_WORLD_BASE.T @ rotation

    return p_base, R_base


def tcp_to_link7(position, rotation):
    """TCP target -> equivalent link7 target."""

    link7_position = (
        position - rotation @ TCP_OFFSET
    )

    # TCP local orientation is identity.
    return link7_position, rotation.copy()


def make_pose(position, rotation, stamp):
    msg = PoseStamped()

    msg.header.frame_id = OUTPUT_FRAME
    msg.header.stamp.sec = int(stamp[0])
    msg.header.stamp.nanosec = int(stamp[1])

    msg.pose.position.x = float(position[0])
    msg.pose.position.y = float(position[1])
    msg.pose.position.z = float(position[2])

    q = matrix_to_quaternion(rotation)

    msg.pose.orientation.x = float(q[0])
    msg.pose.orientation.y = float(q[1])
    msg.pose.orientation.z = float(q[2])
    msg.pose.orientation.w = float(q[3])

    return msg


class GraspPoseNode(Node):

    def __init__(self):
        super().__init__("nero_grasp_pose")

        self.cfg = json.loads(
            (ROOT / "config.json").read_text(
                encoding="utf-8"
            )
        )

        self.colors = self.cfg["targets"]

        self.clearance_z = float(
            self.cfg["clearance_z_m"]
        )

        self.publishers_map = {}
        self.last_log = {}
        self.last_stamp = -1

        input_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        self.create_subscription(
            String,
            INPUT_TOPIC,
            self.on_detection,
            input_qos
        )

        for color in self.colors:
            for kind in (
                "pregrasp_pose",
                "grasp_pose",
                "link7_pregrasp_pose",
                "link7_grasp_pose"
            ):
                topic = (
                    f"/nero_lab/target/{color}/{kind}"
                )

                self.publishers_map[(color, kind)] = (
                    self.create_publisher(
                        PoseStamped,
                        topic,
                        1
                    )
                )

        self.get_logger().info(
            "抓取位姿生成节点已启动"
        )

        self.get_logger().info(
            "输入: " + INPUT_TOPIC
        )

        self.get_logger().info(
            "输出坐标系: base_link"
        )

        self.get_logger().info(
            "仅发布目标位姿，不控制机械臂"
        )

    def on_detection(self, msg):

        try:
            data = json.loads(msg.data)

            if data["world_frame_id"] != "world":
                raise ValueError("未知世界坐标系")

            stamp = data["stamp"]

            if (
                len(stamp) != 2
                or not 0 <= int(stamp[1]) < 1000000000
            ):
                raise ValueError("无效时间戳")

            stamp_ns = (
                int(stamp[0]) * 1000000000
                + int(stamp[1])
            )

            now_ns = self.get_clock().now().nanoseconds
            age = (now_ns - stamp_ns) / 1e9

            # Reject expired, future, duplicate and
            # out-of-order detection messages.
            if stamp_ns <= 0:
                return

            if age > MAX_AGE_SEC or age < -0.25:
                return

            if stamp_ns <= self.last_stamp:
                return

            self.last_stamp = stamp_ns

            for detection in data["detections"]:

                color = detection["color"]

                if color not in self.colors:
                    continue

                center = np.asarray(
                    detection["world_xyz"],
                    dtype=float
                )

                if (
                    center.shape != (3,)
                    or not np.all(np.isfinite(center))
                ):
                    continue

                self.generate_poses(
                    color,
                    center,
                    stamp,
                    age
                )

        except (KeyError, TypeError, ValueError) as exc:
            self.get_logger().warning(
                f"检测数据无效: {exc}"
            )

    def generate_poses(
        self, color, center_world, stamp, age
    ):

        # 1. Generate grasp orientation.
        yaw = float(
            self.colors[color]["yaw_rad"]
        )

        R_world = down_rotation(yaw)

        # 2. Generate TCP targets in world.
        pre_world = center_world.copy()
        pre_world[2] = self.clearance_z

        grasp_world = (
            center_world + GRASP_OFFSET
        )

        if pre_world[2] <= grasp_world[2]:
            return

        # 3. Convert both targets to base_link.
        pre_base, R_base = world_to_base(
            pre_world, R_world
        )

        grasp_base, _ = world_to_base(
            grasp_world, R_world
        )

        # 4. Convert TCP targets into link7 targets.
        pre_link7, _ = tcp_to_link7(
            pre_base, R_base
        )

        grasp_link7, _ = tcp_to_link7(
            grasp_base, R_base
        )

        targets = {
            "pregrasp_pose": pre_base,
            "grasp_pose": grasp_base,
            "link7_pregrasp_pose": pre_link7,
            "link7_grasp_pose": grasp_link7
        }

        # 5. Publish complete seven-component poses.
        for kind, position in targets.items():

            pose = make_pose(
                position,
                R_base,
                stamp
            )

            self.publishers_map[
                (color, kind)
            ].publish(pose)

        # Print a short report every two seconds.
        now = time.monotonic()

        if now - self.last_log.get(color, 0) >= 2:

            self.last_log[color] = now

            q = matrix_to_quaternion(R_base)

            self.get_logger().info(
                f"\n===== {color.upper()} ====="
                f"\n视觉中心 world: "
                f"{np.round(center_world, 4)}"
                f"\n预抓取 TCP: "
                f"{np.round(pre_base, 4)}"
                f"\n抓取 TCP: "
                f"{np.round(grasp_base, 4)}"
                f"\n抓取 link7: "
                f"{np.round(grasp_link7, 4)}"
                f"\n四元数 xyzw: "
                f"{np.round(q, 5)}"
                f"\n四元数模长: "
                f"{np.linalg.norm(q):.6f}"
                f"\n检测年龄: {age*1000:.1f} ms"
            )


def main():
    rclpy.init()
    node = GraspPoseNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
