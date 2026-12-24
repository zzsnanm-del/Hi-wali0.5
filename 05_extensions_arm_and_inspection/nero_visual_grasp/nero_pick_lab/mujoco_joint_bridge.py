#!/usr/bin/env python3

import json
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from dds_transport import configure_local_rgbd


class JointBridge(Node):

    def __init__(self):
        super().__init__("nero_mujoco_joint_bridge")

        self.client = self.create_client(
            Trigger, "/nero_lab/control/status"
        )

        self.arm_pub = self.create_publisher(
            JointState, "/nero_lab/joint_states", 10
        )

        self.moveit_pub = self.create_publisher(
            JointState, "/nero_lab/moveit_joint_states", 10
        )

        self.pending = None
        self.timer = self.create_timer(0.05, self.update)

        self.get_logger().info(
            "Joint bridge V3: arm + measured gripper"
        )

    def update(self):

        if not self.client.service_is_ready():
            return

        if self.pending is not None:
            if not self.pending.done():
                return

        self.request_stamp = self.get_clock().now().to_msg()

        self.pending = self.client.call_async(
            Trigger.Request()
        )

        self.pending.add_done_callback(self.publish_state)

    def publish_state(self, future):

        try:
            response = future.result()

            if not response.success:
                return

            data = json.loads(response.message)

            q = list(data["joints_rad"])
            dq = list(data["joint_velocity_rad_s"])

            fingers = data["gripper_joint_positions_m"]
            finger_vel = data["gripper_joint_velocities_m_s"]

            if len(q) != 7 or len(dq) != 7:
                return

            if len(fingers) != 2 or len(finger_vel) != 2:
                return

            if not all(math.isfinite(x) for x in
                       q + dq + fingers + finger_vel):
                return

            # Convert two MuJoCo finger joints into
            # the official ROS gripper joint.
            width = fingers[0] - fingers[1]
            width_vel = finger_vel[0] - finger_vel[1]

            if not -0.002 <= width <= 0.102:
                raise ValueError("Gripper state outside limits")

            width = max(0.0, min(0.1, width))

            msg = JointState()
            msg.header.stamp = self.request_stamp
            msg.header.frame_id = "base_link"
            msg.name = [f"joint{i}" for i in range(1, 8)]
            msg.position = q
            msg.velocity = dq

            self.arm_pub.publish(msg)

            full = JointState()
            full.header = msg.header
            full.name = msg.name + ["gripper"]
            full.position = q + [width]
            full.velocity = dq + [width_vel]

            self.moveit_pub.publish(full)

        except Exception as exc:
            self.get_logger().warning(str(exc))


def main():

    configure_local_rgbd()
    rclpy.init()

    node = JointBridge()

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
