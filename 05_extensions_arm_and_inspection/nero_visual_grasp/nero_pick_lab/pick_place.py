#!/usr/bin/env python3
"""NERO 七自由度机械臂 MuJoCo + MoveIt 2 视觉抓取与放置编排主节点（仅仿真闭环）。

工作流：
  订阅腕部 RGB-D 视觉检测目标 → 同步 MoveIt 2 规划场景碰撞物体 → 规划预抓取/抓取/抬升/投放
  笛卡尔与关节空间轨迹 → 通过 ExecuteTrajectory 与夹爪 Action Server 驱动 MuJoCo 机械臂执行。
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import rclpy

from rclpy.action import ActionClient
from action_msgs.msg import GoalStatus

from moveit_msgs.action import ExecuteTrajectory

from moveit_msgs.msg import (
    AttachedCollisionObject,
    CollisionObject,
    AllowedCollisionEntry,
    PlanningSceneComponents,
    RobotTrajectory,
    Constraints,
    PositionConstraint,
    OrientationConstraint,
)

from moveit_msgs.srv import (
    ApplyPlanningScene,
    GetPlanningScene,
    GetMotionPlan,
    GetCartesianPath,
    GetStateValidity,
)

from shape_msgs.msg import SolidPrimitive

from test_cartesian_grasp import (
    CartesianTest, xyz, angle, key
)

from planning_scene_node import make_box
from nero_client import NeroClient
from dds_transport import configure_local_rgbd


FINGERS = ["gripper_link1", "gripper_link2"]

CFG = json.loads(
    Path(__file__).with_name("config.json").read_text()
)


class PickPlace(CartesianTest):

    def __init__(self, color):

        super().__init__(color)

        self.color = color
        self.object_id = "cube_" + color

        self.apply_client = self.create_client(
            ApplyPlanningScene,
            "/apply_planning_scene"
        )

        self.motion_client = self.create_client(
            GetMotionPlan,
            "/plan_kinematic_path"
        )

        self.execute_client = ActionClient(
            self, ExecuteTrajectory,
            "/execute_trajectory"
        )

        self.baseline_acm = None

    def pp_scene(self):

        req = GetPlanningScene.Request()

        req.components.components = (
            PlanningSceneComponents.ROBOT_STATE
            | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
            | PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
            | PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        )

        return self.call(
            self.scene_client, req
        ).scene

    def pp_state(self, robot):

        deadline = time.monotonic() + 8

        while time.monotonic() < deadline:

            status = robot.status()

            if status["state"] in ("ERROR", "STOPPED"):
                raise RuntimeError(status["state"])

            if (
                status["state"] != "IDLE"
                or status["current_target"] is not None
                or max(map(
                    abs, status["joint_velocity_rad_s"]
                )) > 0.03
            ):
                time.sleep(0.05)
                continue

            scene = self.pp_scene()

            state = scene.robot_state

            mapping = dict(zip(
                state.joint_state.name,
                state.joint_state.position
            ))

            error = max(
                abs(mapping[f"joint{i}"]-q)
                for i, q in enumerate(
                    status["joints_rad"], 1
                )
            )

            f1, f2 = status["gripper_joint_positions_m"]

            if (
                error <= 0.002
                and abs(mapping["gripper"]-(f1-f2)) <= 0.002
            ):
                return state, self.fk_pose(state), status

            time.sleep(0.05)

        raise RuntimeError("Robot state synchronization failed")

    def pp_apply(self, *, attached=None, world=None, acm=None):

        req = ApplyPlanningScene.Request()

        req.scene.is_diff = True
        req.scene.robot_state.is_diff = True

        if attached is not None:
            req.scene.robot_state.attached_collision_objects = attached

        if world is not None:
            req.scene.world.collision_objects = world

        if acm is not None:
            req.scene.allowed_collision_matrix = acm

        if not self.call(self.apply_client, req).success:
            raise RuntimeError("Planning Scene update failed")

    def pp_collision_rules(self, *, fingers=False, table=False):

        matrix = copy.deepcopy(self.baseline_acm)

        def ensure(name):

            if name not in matrix.entry_names:

                matrix.entry_names.append(name)

                for row in matrix.entry_values:
                    row.enabled = list(row.enabled) + [False]

                row = AllowedCollisionEntry()

                row.enabled = [
                    False
                ] * len(matrix.entry_names)

                matrix.entry_values.append(row)

            return matrix.entry_names.index(name)

        def allow(a, b):

            i = ensure(a)
            j = ensure(b)

            matrix.entry_values[i].enabled[j] = True
            matrix.entry_values[j].enabled[i] = True

        if fingers:
            for link in FINGERS:
                allow(self.object_id, link)

        if table:
            allow(self.object_id, "workbench")

        self.pp_apply(acm=matrix)

    @staticmethod
    def pp_require(result):

        if not result["success"]:
            raise RuntimeError(str(result))

        return result

    def pp_set_motion_context(self, robot, mode):

        self.pp_require(robot._request(
            "set_context",
            {"mode": mode, "color": self.color},
            10
        ))

    def pp_box(self, status):

        return make_box(
            self.object_id,
            status["objects"][self.color]["xyz_m"],
            [CFG["cube_edge_m"]]*3,
            status["object_quaternion_xyzw"][self.color]
        )

    def pp_attach(self, status):

        obj = AttachedCollisionObject()

        obj.link_name = "tcp_link"
        obj.touch_links = FINGERS

        # Attach measured collision geometry only.
        # No physical weld or teleportation.
        obj.object = self.pp_box(status)

        self.pp_apply(attached=[obj])

        scene = self.pp_scene()

        ids = {
            a.object.id
            for a in scene.robot_state.attached_collision_objects
        }

        world_ids = {
            o.id for o in scene.world.collision_objects
        }

        if (
            self.object_id not in ids
            or self.object_id in world_ids
        ):
            raise RuntimeError("Attachment failed")

    def pp_detach(self, status):

        obj = AttachedCollisionObject()

        obj.link_name = "tcp_link"
        obj.object.id = self.object_id
        obj.object.operation = CollisionObject.REMOVE

        self.pp_apply(attached=[obj])
        self.pp_apply(world=[self.pp_box(status)])

        scene = self.pp_scene()

        if any(
            a.object.id == self.object_id
            for a in scene.robot_state.attached_collision_objects
        ):
            raise RuntimeError("Detach failed")

    def pp_check(self, state):

        req = GetStateValidity.Request()
        req.robot_state = state
        req.group_name = ""

        result = self.call(self.validity_client, req)

        if not result.valid:

            pairs = [
                (c.contact_body_1, c.contact_body_2)
                for c in result.contacts
            ]

            raise RuntimeError(
                f"Invalid robot state: {pairs}"
            )

    def pp_execute(self, trajectory, robot):

        state, _, _ = self.pp_state(robot)

        jt = trajectory.joint_trajectory

        if len(jt.points) < 2:
            raise RuntimeError("Empty trajectory")

        mapping = dict(zip(
            state.joint_state.name,
            state.joint_state.position
        ))

        error = max(
            abs(mapping[n]-q)
            for n, q in zip(
                jt.joint_names,
                jt.points[0].positions
            )
        )

        if error > 0.005:
            raise RuntimeError("Trajectory start mismatch")

        for point in jt.points:

            sample = self.trajectory_state(
                state, jt, point
            )

            self.pp_check(sample)

        if not self.execute_client.wait_for_server(
            timeout_sec=5
        ):
            raise RuntimeError("MoveIt execution unavailable")

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory

        if hasattr(goal, "controller_names"):
            goal.controller_names = [
                "nero_sim_arm_controller"
            ]

        handle = None

        try:

            future = self.execute_client.send_goal_async(goal)

            rclpy.spin_until_future_complete(
                self, future, timeout_sec=5
            )

            if not future.done():
                raise RuntimeError("Execution request timeout")

            handle = future.result()

            if not handle.accepted:
                raise RuntimeError("Execution rejected")

            future = handle.get_result_async()

            rclpy.spin_until_future_complete(
                self, future, timeout_sec=90
            )

            if not future.done():
                raise RuntimeError("Execution timeout")

            response = future.result()

            if (
                response.status != GoalStatus.STATUS_SUCCEEDED
                or response.result.error_code.val != 1
            ):
                raise RuntimeError(
                    f"MoveIt execution failed: "
                    f"{response.result.error_code.val}"
                )

        except (Exception, KeyboardInterrupt):

            if handle is not None and handle.accepted:
                try:
                    future = handle.cancel_goal_async()
                    rclpy.spin_until_future_complete(
                        self, future, timeout_sec=3
                    )
                except Exception:
                    pass

            robot.stop()
            raise

    def pp_cartesian(self, robot, target):

        state, start, _ = self.pp_state(robot)

        if (
            np.linalg.norm(xyz(start)-xyz(target)) < 0.0005
            and angle(start, target) < 0.3
        ):
            return

        req = GetCartesianPath.Request()

        req.header.frame_id = "base_link"
        req.start_state = state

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

        response = self.call(
            self.cartesian_client, req
        )

        print("Cartesian fraction:", response.fraction)

        if (
            response.error_code.val != 1
            or response.fraction < 0.999999
        ):
            raise RuntimeError("Incomplete Cartesian path")

        jt = response.solution.joint_trajectory

        if len(jt.points) < 2:
            raise RuntimeError("Empty Cartesian path")

        last = self.trajectory_state(
            state, jt, jt.points[-1]
        )

        end = self.fk_pose(last)

        if (
            np.linalg.norm(xyz(end)-xyz(target)) > 0.003
            or angle(end, target) > 3
        ):
            raise RuntimeError("Cartesian endpoint invalid")

        self.pp_execute(response.solution, robot)

        _, actual, _ = self.pp_state(robot)

        if (
            np.linalg.norm(xyz(actual)-xyz(target)) > 0.005
            or angle(actual, target) > 3
        ):
            raise RuntimeError("Cartesian tracking failure")

    def pp_move_to(self, robot, target):

        state, _, _ = self.pp_state(robot)

        self.pp_check(state)

        req = GetMotionPlan.Request()

        motion = req.motion_plan_request

        motion.group_name = "arm"
        motion.start_state = state

        motion.allowed_planning_time = 8.0
        motion.num_planning_attempts = 5

        motion.max_velocity_scaling_factor = 0.15
        motion.max_acceleration_scaling_factor = 0.15

        goal = Constraints()

        pc = PositionConstraint()

        pc.header.frame_id = "base_link"
        pc.link_name = "tcp_link"
        pc.weight = 1.0

        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [0.003]

        pc.constraint_region.primitives = [sphere]
        pc.constraint_region.primitive_poses = [target]

        oc = OrientationConstraint()

        oc.header.frame_id = "base_link"
        oc.link_name = "tcp_link"
        oc.orientation = target.orientation
        oc.absolute_x_axis_tolerance = 0.03
        oc.absolute_y_axis_tolerance = 0.03
        oc.absolute_z_axis_tolerance = 0.03
        oc.weight = 1.0

        goal.position_constraints = [pc]
        goal.orientation_constraints = [oc]

        motion.goal_constraints = [goal]

        response = self.call(
            self.motion_client, req
        ).motion_plan_response

        if response.error_code.val != 1:
            raise RuntimeError(
                f"MoveIt planning failed: "
                f"{response.error_code.val}"
            )

        self.pp_execute(response.trajectory, robot)

    def run_task(self):

        with NeroClient() as robot:

            try:

                _, _, status = self.pp_state(robot)

                if status["held_color"] is not None:
                    raise RuntimeError("Gripper already loaded")

                if status["objects"][self.color]["sorted"]:
                    print("Object already sorted")
                    return

                scene = self.pp_scene()

                required = {
                    "workbench", "obstacle",
                    "cube_red", "cube_green", "cube_blue"
                }

                ids = {
                    o.id for o in scene.world.collision_objects
                }

                if not required.issubset(ids):
                    raise RuntimeError("Incomplete collision scene")

                if scene.robot_state.attached_collision_objects:
                    raise RuntimeError("Existing attached object")

                self.baseline_acm = copy.deepcopy(
                    scene.allowed_collision_matrix
                )

                print("\n[1/8] Open gripper and vision planning")

                self.pp_require(robot.open_gripper())
                self.pp_set_motion_context(robot, "none")

                self.plan()

                jt = self.planned_trajectory

                if jt is None or not jt.points:
                    raise RuntimeError("Pregrasp planning failed")

                stamp = key(self.planned_target)

                self.wait_until(
                    lambda: stamp in self.grasp_targets
                )

                grasp = copy.deepcopy(
                    self.grasp_targets[stamp]
                ).pose

                self.wait_until(self.fresh_target)

                latest_stamp = key(self.target)

                self.wait_until(
                    lambda: latest_stamp in self.grasp_targets
                )

                latest = self.grasp_targets[latest_stamp].pose

                if (
                    np.linalg.norm(xyz(latest)-xyz(grasp)) > 0.003
                    or angle(latest, grasp) > 1
                ):
                    raise RuntimeError("Vision target moved")

                print("\n[2/8] Execute MoveIt pregrasp")

                trajectory = RobotTrajectory()
                trajectory.joint_trajectory = jt

                self.pp_execute(trajectory, robot)

                pregrasp = copy.deepcopy(grasp)
                pregrasp.position.z = CFG["clearance_z_m"]

                # Correct the residual pregrasp error.
                self.pp_cartesian(robot, pregrasp)

                print("\n[3/8] Cartesian descent")

                self.pp_set_motion_context(robot, "approach")
                self.pp_collision_rules(fingers=True)

                self.pp_cartesian(robot, grasp)

                print("\n[4/8] Physical grasp")

                result = self.pp_require(
                    robot.close_gripper(color=self.color)
                )

                if not result["both_fingers_contact"]:
                    raise RuntimeError("Bilateral contact missing")

                _, actual, status = self.pp_state(robot)

                if status["held_color"] != self.color:
                    raise RuntimeError("Grasp not confirmed")

                initial_z = status["objects"][
                    self.color
                ]["xyz_m"][2]

                self.pp_attach(status)

                print("\n[5/8] Lift attached object")

                self.pp_set_motion_context(robot, "lift")
                self.pp_collision_rules(table=True)

                lift = copy.deepcopy(actual)
                lift.position.z = CFG["clearance_z_m"]

                self.pp_cartesian(robot, lift)

                _, actual, status = self.pp_state(robot)

                if (
                    status["held_color"] != self.color
                    or status["objects"][self.color]["xyz_m"][2]
                    - initial_z < 0.07
                ):
                    raise RuntimeError("Physical lift failed")

                print("\n[6/8] MoveIt collision-aware transport")

                self.pp_collision_rules()
                self.pp_set_motion_context(robot, "carry")

                drop_x, drop_y = CFG["targets"][
                    self.color
                ]["drop_xy"]

                above_drop = copy.deepcopy(actual)

                above_drop.position.x = -drop_x
                above_drop.position.y = -drop_y
                above_drop.position.z = CFG["clearance_z_m"]

                self.pp_move_to(robot, above_drop)

                print("\n[7/8] Lower and release")

                self.pp_set_motion_context(robot, "place")

                _, actual, _ = self.pp_state(robot)

                _, actual, place_status = self.pp_state(robot)

                place = copy.deepcopy(actual)

                cube_xyz = np.asarray(
                    place_status["objects"][self.color]["xyz_m"]
                )

                tcp_xyz = np.asarray(
                    place_status["tcp_pose"]["xyz_m"]
                )

                # Actual vertical offset between TCP and payload.
                offset_z = tcp_xyz[2] - cube_xyz[2]

                # Payload vertical extent from its actual orientation.
                q = np.asarray(
                    place_status["object_quaternion_xyzw"][self.color]
                )

                q = q / np.linalg.norm(q)
                x, y, z, w = q

                rotation_z = np.array([
                    2 * (x*z - y*w),
                    2 * (y*z + x*w),
                    1 - 2 * (x*x + y*y)
                ])

                half_extent_z = (
                    CFG["cube_edge_m"] / 2
                    * np.sum(np.abs(rotation_z))
                )

                release_clearance = 0.012

                place.position.z = float(
                    CFG["surface_z"]
                    + half_extent_z
                    + offset_z
                    + release_clearance
                )

                print("Payload offset (mm):", offset_z * 1000)
                print("Payload half-height (mm):", half_extent_z * 1000)
                print("Corrected TCP Z (m):", place.position.z)

                self.pp_cartesian(robot, place)

                result = self.pp_require(robot._request(
                    "release_payload",
                    {"color": self.color},
                    10
                ))

                print(result)

                _, _, status = self.pp_state(robot)

                self.pp_detach(status)
                self.pp_collision_rules(fingers=True)

                print("\n[8/8] Retreat")

                _, actual, _ = self.pp_state(robot)

                retreat = copy.deepcopy(actual)
                retreat.position.z = CFG["clearance_z_m"]

                self.pp_cartesian(robot, retreat)

                self.pp_collision_rules()
                self.pp_set_motion_context(robot, "none")

                _, _, status = self.pp_state(robot)

                if not status["objects"][self.color]["sorted"]:
                    raise RuntimeError("Final placement failed")

                print("\n===== PICK AND PLACE SUCCESS =====")
                print("Color:", self.color)
                print(
                    "Final cube position:",
                    status["objects"][self.color]["xyz_m"]
                )

            except (Exception, KeyboardInterrupt):

                # Never release a held object automatically.
                try:
                    status = robot.status()
                    print("Failure state:", status["state"])
                    print("Held object:", status["held_color"])
                    robot.stop()
                except Exception:
                    pass

                print("Task stopped. Inspect before recovery.")
                raise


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

    if not args.execute:
        print("Use --execute to start the simulation task")
        return

    configure_local_rgbd()
    rclpy.init()

    node = PickPlace(args.color)

    try:
        node.run_task()
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
