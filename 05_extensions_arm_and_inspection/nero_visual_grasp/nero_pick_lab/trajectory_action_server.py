#!/usr/bin/env python3

import json
import math
import time

from threading import Lock, Event
from uuid import uuid4

import rclpy

from rclpy.node import Node
from rclpy.action import (
    ActionServer,
    GoalResponse,
    CancelResponse,
)
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.signals import SignalHandlerOptions

from control_msgs.action import FollowJointTrajectory
from std_msgs.msg import String
from std_srvs.srv import Trigger

from dds_transport import configure_local_rgbd


ACTION = "/nero_sim_arm_controller/follow_joint_trajectory"
CONTROL = "/nero_lab/control"

JOINTS = [f"joint{i}" for i in range(1, 8)]

FJT = FollowJointTrajectory


def duration(msg):
    return msg.sec + msg.nanosec / 1e9


def set_duration(msg, seconds):
    ns = round(seconds * 1e9)
    msg.sec = ns // 1000000000
    msg.nanosec = ns % 1000000000


class TrajectoryServer(Node):

    def __init__(self):

        super().__init__("nero_trajectory_action_server")

        self.group = ReentrantCallbackGroup()
        self.lock = Lock()

        self.reserved = False
        self.faulted = False
        self.request_id = None
        self.reply = None
        self.done = Event()
        self.shutdown_requested = Event()

        self.commands = self.create_publisher(
            String, CONTROL + "/command", 20
        )

        self.results = self.create_subscription(
            String,
            CONTROL + "/result",
            self.on_result,
            20,
            callback_group=self.group
        )

        self.status_client = self.create_client(
            Trigger,
            CONTROL + "/status",
            callback_group=self.group
        )

        self.server = ActionServer(
            self,
            FJT,
            ACTION,
            execute_callback=self.execute,
            goal_callback=self.accept_goal,
            cancel_callback=self.accept_cancel,
            callback_group=self.group,
        )

        self.get_logger().info(
            "Simulation trajectory action ready: " + ACTION
        )

    def validate(self, request):

        jt = request.trajectory

        if len(jt.joint_names) != 7:
            return "Expected seven joints"

        if set(jt.joint_names) != set(JOINTS):
            return "Invalid joint names"

        if not 2 <= len(jt.points) <= 10000:
            return "Invalid point count"

        if jt.header.stamp.sec or jt.header.stamp.nanosec:
            return "Scheduled timestamps not supported"

        if (
            request.multi_dof_trajectory.points
            or request.multi_dof_trajectory.joint_names
        ):
            return "Multi-DOF trajectories not supported"

        if (
            request.component_path_tolerance
            or request.component_goal_tolerance
            or duration(request.goal_time_tolerance) != 0
        ):
            return "Custom component/time tolerances unsupported"

        for tolerance in (
            list(request.path_tolerance)
            + list(request.goal_tolerance)
        ):
            if (
                tolerance.position != 0
                or tolerance.velocity != 0
                or tolerance.acceleration != 0
            ):
                return "Custom tolerances not supported"

        times = [
            duration(p.time_from_start)
            for p in jt.points
        ]

        if (
            times[0] != 0
            or times[-1] > 60
            or any(b <= a for a, b in zip(times, times[1:]))
        ):
            return "Invalid trajectory timing"

        for p in jt.points:

            if len(p.positions) != 7:
                return "Invalid positions"

            if len(p.velocities) not in (0, 7):
                return "Invalid velocities"

            if len(p.accelerations) not in (0, 7):
                return "Invalid accelerations"

            if p.effort:
                return "Effort trajectories unsupported"

            values = (
                list(p.positions)
                + list(p.velocities)
                + list(p.accelerations)
            )

            if not all(math.isfinite(x) for x in values):
                return "Nonfinite trajectory values"

        return None

    def accept_goal(self, request):

        error = self.validate(request)

        if error:
            self.get_logger().warning(error)
            return GoalResponse.REJECT

        with self.lock:

            if (
                self.reserved
                or self.faulted
                or self.shutdown_requested.is_set()
            ):
                return GoalResponse.REJECT

            if (
                self.commands.get_subscription_count() != 1
                or self.results.get_publisher_count() != 1
                or not self.status_client.service_is_ready()
            ):
                self.get_logger().warning(
                    "Simulation controller unavailable or duplicated"
                )
                return GoalResponse.REJECT

            self.reserved = True

        return GoalResponse.ACCEPT

    def accept_cancel(self, goal_handle):
        return CancelResponse.ACCEPT

    def publish_command(self, command):

        self.commands.publish(
            String(data=json.dumps(
                command, allow_nan=False
            ))
        )

    def cancel_command(self, request_id):

        self.publish_command({
            "id": uuid4().hex,
            "op": "cancel",
            "args": {"target_id": request_id},
        })

    def on_result(self, msg):

        try:
            data = json.loads(msg.data)
        except ValueError:
            return

        with self.lock:

            if data.get("id") == self.request_id:

                self.reply = data
                self.done.set()

    def publish_feedback(self, goal_handle, status, request_id):

        task = status.get("current_target") or {}

        if task.get("id") != request_id:
            return

        sample = status.get("trajectory_feedback")

        if not sample:
            return

        names = list(
            goal_handle.request.trajectory.joint_names
        )

        order = [JOINTS.index(n) for n in names]

        desired = [
            sample["desired"][i] for i in order
        ]

        actual = [
            sample["actual"][i] for i in order
        ]

        msg = FJT.Feedback()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = names

        msg.desired.positions = desired
        msg.actual.positions = actual

        msg.error.positions = [
            d-a for d, a in zip(desired, actual)
        ]

        for point in (
            msg.desired, msg.actual, msg.error
        ):
            set_duration(
                point.time_from_start,
                sample["time_s"]
            )

        goal_handle.publish_feedback(msg)

    def execute(self, goal_handle):

        result = FJT.Result()

        request_id = uuid4().hex
        submitted = False
        confirmed = False
        status_future = None

        try:

            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                result.error_code = FJT.Result.INVALID_GOAL
                result.error_string = "Cancelled before execution"
                return result

            jt = goal_handle.request.trajectory

            points = [
                {
                    "positions": list(p.positions),
                    "velocities": list(p.velocities),
                    "accelerations": list(p.accelerations),
                    "effort": list(p.effort),
                    "time_s": duration(p.time_from_start),
                }
                for p in jt.points
            ]

            with self.lock:

                self.request_id = request_id
                self.reply = None
                self.done.clear()

            self.publish_command({
                "id": request_id,
                "op": "follow_trajectory",
                "args": {
                    "joint_names": list(jt.joint_names),
                    "points": points,
                },
                "timeout_s": 90,
            })

            submitted = True

            deadline = time.monotonic() + 90
            cancel_sent = False

            while not self.done.wait(0.05):

                now = time.monotonic()

                if (
                    goal_handle.is_cancel_requested
                    or self.shutdown_requested.is_set()
                    or now >= deadline
                ) and not cancel_sent:

                    self.cancel_command(request_id)
                    cancel_sent = True
                    deadline = now + 5

                if cancel_sent and now >= deadline:

                    raise RuntimeError(
                        "Controller cancellation not confirmed"
                    )

                if status_future is not None:
                    if status_future.done():

                        try:
                            response = status_future.result()

                            if response.success:
                                self.publish_feedback(
                                    goal_handle,
                                    json.loads(response.message),
                                    request_id
                                )

                        except Exception as exc:
                            self.get_logger().warning(
                                f"Feedback: {exc}"
                            )

                        status_future = None

                if status_future is None:

                    if self.status_client.service_is_ready():

                        status_future = (
                            self.status_client.call_async(
                                Trigger.Request()
                            )
                        )

            with self.lock:
                reply = self.reply

            confirmed = True

            result.error_string = (
                reply.get("reason", "")
                + " "
                + reply.get("detail", "")
            ).strip()

            self.get_logger().info(
                json.dumps(reply, ensure_ascii=False)
            )

            if goal_handle.is_cancel_requested:

                if reply.get("success"):
                    result.error_code = FJT.Result.SUCCESSFUL
                    result.error_string = (
                        "Execution completed before cancellation"
                    )
                else:
                    result.error_code = (
                        FJT.Result.PATH_TOLERANCE_VIOLATED
                    )

                goal_handle.canceled()

            elif reply.get("success") and not cancel_sent:

                result.error_code = FJT.Result.SUCCESSFUL
                goal_handle.succeed()

            else:

                reason = reply.get("reason", "")

                if reason == "invalid_joints":

                    result.error_code = FJT.Result.INVALID_JOINTS

                elif reason == "tracking_error":

                    if "Final error" in reply.get("detail", ""):
                        result.error_code = (
                            FJT.Result.GOAL_TOLERANCE_VIOLATED
                        )
                    else:
                        result.error_code = (
                            FJT.Result.PATH_TOLERANCE_VIOLATED
                        )

                elif reason in {
                    "collision", "stopped", "cancelled", "timeout"
                }:
                    result.error_code = (
                        FJT.Result.PATH_TOLERANCE_VIOLATED
                    )

                else:
                    result.error_code = FJT.Result.INVALID_GOAL

                goal_handle.abort()

            return result

        except Exception as exc:

            if submitted and not confirmed:

                self.cancel_command(request_id)

                # Do not accept another goal when the previous
                # command's terminal state is unknown.
                with self.lock:
                    self.faulted = True

            result.error_code = (
                FJT.Result.PATH_TOLERANCE_VIOLATED
            )

            result.error_string = str(exc)

            if goal_handle.is_active:
                goal_handle.abort()

            return result

        finally:

            if status_future is not None:
                if not status_future.done():
                    self.status_client.remove_pending_request(
                        status_future
                    )

            with self.lock:

                self.request_id = None
                self.reserved = False


def main():

    configure_local_rgbd()

    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = TrajectoryServer()

    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)

    try:
        executor.spin()

    except KeyboardInterrupt:

        node.shutdown_requested.set()

        deadline = time.monotonic() + 7

        while node.reserved and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)

    finally:

        executor.shutdown()
        node.server.destroy()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
