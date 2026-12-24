#!/usr/bin/env python3
"""Plan a NERO motion using a live visual target.
Planning and visualization only. Never execute.
"""

import argparse
import copy
import time

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    DurabilityPolicy,
    qos_profile_sensor_data,
)

from geometry_msgs.msg import Pose, PoseStamped
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from moveit_msgs.msg import (
    RobotState,
    Constraints,
    PositionConstraint,
    OrientationConstraint,
    DisplayTrajectory,
)

from moveit_msgs.srv import (
    GetPositionFK,
    GetMotionPlan,
)


FRAME = "base_link"
TIP = "tcp_link"
GROUP = "arm"

ARM_JOINTS = [
    f"joint{i}" for i in range(1, 8)
]


def position(pose):
    return np.array([
        pose.position.x,
        pose.position.y,
        pose.position.z,
    ])


def quaternion(pose):
    q = np.array([
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,
    ])

    return q / np.linalg.norm(q)


def q_inverse(q):
    return q * np.array([-1., -1., -1., 1.])


def q_multiply(a, b):
    av, aw = a[:3], a[3]
    bv, bw = b[:3], b[3]

    return np.r_[
        aw * bv + bw * av + np.cross(av, bv),
        aw * bw - np.dot(av, bv),
    ]


def rotate(q, v):
    return v + 2 * np.cross(
        q[:3],
        q[3] * v + np.cross(q[:3], v)
    )


def orientation_error(a, b):
    dot = abs(float(np.dot(a, b)))

    return np.degrees(
        2 * np.arccos(np.clip(dot, 0., 1.))
    )


def make_pose(p, q):
    result = Pose()

    result.position.x = float(p[0])
    result.position.y = float(p[1])
    result.position.z = float(p[2])

    q = q / np.linalg.norm(q)

    result.orientation.x = float(q[0])
    result.orientation.y = float(q[1])
    result.orientation.z = float(q[2])
    result.orientation.w = float(q[3])

    return result


class Planner(Node):

    def __init__(self, color):
        super().__init__("nero_visual_moveit_planner")

        self.target = None
        self.joint_state = None

        self.create_subscription(
            PoseStamped,
            f"/nero_lab/target/{color}/link7_pregrasp_pose",
            self.on_target,
            qos_profile_sensor_data,
        )

        self.create_subscription(
            JointState,
            "/nero_lab/moveit_joint_states",
            self.on_joints,
            qos_profile_sensor_data,
        )

        self.fk_client = self.create_client(
            GetPositionFK,
            "/compute_fk",
        )

        self.plan_client = self.create_client(
            GetMotionPlan,
            "/plan_kinematic_path",
        )

        self.display = self.create_publisher(
            DisplayTrajectory,
            "/display_planned_path",
            QoSProfile(
                depth=1,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )

    def on_target(self, msg):
        if msg.header.frame_id == FRAME:
            self.target = msg

    def on_joints(self, msg):
        if set(ARM_JOINTS).issubset(msg.name):
            self.joint_state = msg

    def wait_until(self, condition, timeout=15):
        deadline = time.monotonic() + timeout

        while rclpy.ok():
            if condition():
                return

            if time.monotonic() > deadline:
                raise RuntimeError("等待 ROS 2 数据超时")

            rclpy.spin_once(self, timeout_sec=0.1)

    def call(self, client, request, timeout=20):

        if not client.wait_for_service(timeout_sec=10):
            raise RuntimeError("MoveIt 服务不可用")

        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            self, future, timeout_sec=timeout
        )

        if not future.done():
            raise RuntimeError("MoveIt 服务响应超时")

        return future.result()

    def state(self):
        state = RobotState()
        state.joint_state = copy.deepcopy(
            self.joint_state
        )
        state.is_diff = True

        return state

    def replace_joints(self, state, names, values):
        mapping = dict(zip(
            state.joint_state.name,
            state.joint_state.position,
        ))

        mapping.update(zip(names, values))

        state.joint_state.name = list(mapping.keys())
        state.joint_state.position = list(mapping.values())

        state.joint_state.velocity = []
        state.joint_state.effort = []

        return state

    def fk(self, state, links):

        req = GetPositionFK.Request()

        req.header.frame_id = FRAME
        req.fk_link_names = links
        req.robot_state = state

        res = self.call(self.fk_client, req)

        if res.error_code.val != 1:
            raise RuntimeError(
                f"FK 失败: {res.error_code.val}"
            )

        return {
            name: stamped.pose
            for name, stamped in zip(
                res.fk_link_names,
                res.pose_stamped,
            )
        }

    def verify_models(self):
        print("\n===== 两套机器人模型 FK 对比 =====")

        # Previous MuJoCo grasp IK result.
        reference_joints = [
            -0.38072,
             0.28745,
            -0.11670,
             1.91062,
            -0.28004,
            -0.41231,
             0.60821,
        ]

        reference_position = np.array([
            -0.2721579181,
             0.1173200489,
             0.2764701046,
        ])

        reference_quaternion = np.array([
             0.4281555101,
             0.5627458211,
            -0.5627458211,
             0.4281555101,
        ])

        state = self.replace_joints(
            self.state(),
            ARM_JOINTS,
            reference_joints,
        )

        poses = self.fk(
            state, ["link7", TIP]
        )

        wrist = poses["link7"]
        tcp = poses[TIP]

        p7 = position(wrist)
        q7 = quaternion(wrist)

        pt = position(tcp)
        qt = quaternion(tcp)

        error_mm = np.linalg.norm(
            p7 - reference_position
        ) * 1000

        error_deg = orientation_error(
            q7, reference_quaternion
        )

        print("MoveIt link7:", p7)
        print("MuJoCo link7 参考目标:", reference_position)
        print(f"位置偏差: {error_mm:.3f} mm")
        print(f"姿态偏差: {error_deg:.3f} deg")

        # Abort on significant model mismatch.
        if error_mm > 3 or error_deg > 2:
            raise RuntimeError(
                "两套机器人模型的末端坐标不一致，"
                "停止本次规划"
            )

        # Obtain actual link7 -> tcp_link transform.
        offset = rotate(
            q_inverse(q7), pt - p7
        )

        rotation = q_multiply(
            q_inverse(q7), qt
        )

        print("link7 -> tcp_link 位置:", offset)
        print("link7 -> tcp_link 四元数:", rotation)
        print("参考位姿一致性检查: PASS")

        return offset, rotation

    def fresh_target(self):
        if self.target is None:
            return False

        stamp = self.target.header.stamp

        ns = (
            stamp.sec * 1000000000
            + stamp.nanosec
        )

        age = (
            self.get_clock().now().nanoseconds - ns
        ) / 1e9

        return ns > 0 and -0.25 <= age <= 0.8

    def plan(self):

        print("等待 MoveIt 关节状态...")

        self.wait_until(
            lambda: self.joint_state is not None
        )

        offset, rotation = self.verify_models()

        print("\n等待最新视觉预抓取位姿...")

        self.wait_until(self.fresh_target)

        visual = copy.deepcopy(self.target)

        p7 = position(visual.pose)
        q7 = quaternion(visual.pose)

        # Convert visual link7 target to MoveIt tcp_link.
        target_p = p7 + rotate(q7, offset)

        target_q = q_multiply(q7, rotation)
        target_q /= np.linalg.norm(target_q)

        goal_pose = make_pose(
            target_p, target_q
        )

        print("\n===== MoveIt 目标位姿 =====")
        print("坐标系:", FRAME)
        print("末端连杆:", TIP)
        print("视觉 link7 XYZ:", p7)
        print("MoveIt tcp_link XYZ:", target_p)
        print("四元数 xyzw:", target_q)

        # Position goal: sphere of radius 5 mm.
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.005]

        pc = PositionConstraint()
        pc.header.frame_id = FRAME
        pc.link_name = TIP
        pc.weight = 1.0

        pc.constraint_region.primitives = [sphere]

        region_pose = make_pose(
            target_p,
            np.array([0., 0., 0., 1.])
        )

        pc.constraint_region.primitive_poses = [
            region_pose
        ]

        # Orientation goal: 0.05 rad per axis.
        oc = OrientationConstraint()
        oc.header.frame_id = FRAME
        oc.link_name = TIP
        oc.orientation = goal_pose.orientation

        oc.absolute_x_axis_tolerance = 0.05
        oc.absolute_y_axis_tolerance = 0.05
        oc.absolute_z_axis_tolerance = 0.05
        oc.weight = 1.0

        goal = Constraints()
        goal.position_constraints = [pc]
        goal.orientation_constraints = [oc]

        req = GetMotionPlan.Request()
        motion = req.motion_plan_request

        motion.group_name = GROUP
        motion.start_state = self.state()
        motion.goal_constraints = [goal]
        motion.allowed_planning_time = 8.0
        motion.num_planning_attempts = 5

        motion.max_velocity_scaling_factor = 0.2
        motion.max_acceleration_scaling_factor = 0.2

        print("\n===== 请求 MoveIt 2 规划 =====")
        print("起点来自 MuJoCo 实际关节状态")
        print("本程序不会执行轨迹")

        response = self.call(
            self.plan_client, req, timeout=30
        )

        result = response.motion_plan_response

        print("MoveIt error_code:", result.error_code.val)
        print("规划耗时:", result.planning_time, "s")

        if result.error_code.val != 1:
            raise RuntimeError("MoveIt 运动规划失败")

        trajectory = result.trajectory
        jt = trajectory.joint_trajectory

        if not jt.points:
            raise RuntimeError("规划轨迹为空")

        last = jt.points[-1]
        duration = (
            last.time_from_start.sec
            + last.time_from_start.nanosec / 1e9
        )

        print("轨迹关节:", list(jt.joint_names))
        print("轨迹点数量:", len(jt.points))
        print("轨迹时长:", duration, "s")

        # Verify planned endpoint with MoveIt FK.
        final_state = self.replace_joints(
            copy.deepcopy(result.trajectory_start),
            jt.joint_names,
            last.positions,
        )

        final = self.fk(
            final_state, [TIP]
        )[TIP]

        pos_err = np.linalg.norm(
            position(final) - target_p
        ) * 1000

        rot_err = orientation_error(
            quaternion(final), target_q
        )

        print("\n===== 规划终点 FK 检查 =====")
        print("实际终点:", position(final))
        print(f"位置误差: {pos_err:.3f} mm")
        print(f"姿态误差: {rot_err:.3f} deg")

        if pos_err > 6 or rot_err > 5:
            raise RuntimeError("规划终点偏差过大")

        display = DisplayTrajectory()
        display.model_id = "agx_arm"
        display.trajectory_start = result.trajectory_start
        display.trajectory = [trajectory]

        self.display.publish(display)

        print("\nPASS: 视觉目标运动规划成功")
        print("请观察 RViz 中的规划动画")
        print("没有发送任何轨迹执行指令")

        deadline = time.monotonic() + 3

        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--color",
        choices=["red", "green", "blue"],
        default="red",
    )

    args = parser.parse_args()

    rclpy.init()
    node = Planner(args.color)

    try:
        node.plan()

    except Exception as exc:
        print("\nFAIL:", exc)
        raise SystemExit(1)

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
