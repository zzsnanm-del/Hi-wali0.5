#!/usr/bin/env python3

import json
import math
import time

from threading import Event, Lock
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

from control_msgs.action import GripperCommand
from std_msgs.msg import String
from std_srvs.srv import Trigger

from dds_transport import configure_local_rgbd


ACTION = "/nero_sim_gripper_controller/gripper_cmd"
CONTROL = "/nero_lab/control"

MIN_WIDTH = 0.022
MAX_WIDTH = 0.072
WIDTH_TOL = 0.0015


class GripperServer(Node):

    def __init__(self):

        super().__init__("nero_gripper_action_server")

        self.group = ReentrantCallbackGroup()
        self.lock = Lock()

        self.busy = False
        self.faulted = False
        self.closing = Event()

        self.request_id = None
        self.reply = None
        self.done = Event()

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
            GripperCommand,
            ACTION,
            execute_callback=self.execute,
            goal_callback=self.accept_goal,
            cancel_callback=self.accept_cancel,
            callback_group=self.group
        )

        self.get_logger().info(
            "Gripper Action ready: " + ACTION
        )

    def accept_goal(self, request):

        width = request.command.position
        effort = request.command.max_effort

        if not math.isfinite(width):
            return GoalResponse.REJECT

        if not MIN_WIDTH <= width <= MAX_WIDTH:
            self.get_logger().warning(
                "Gripper width outside supported range"
            )
            return GoalResponse.REJECT

        if effort != 0.0:
            self.get_logger().warning(
                "Explicit force limits are unsupported"
            )
            return GoalResponse.REJECT

        with self.lock:

            if (
                self.busy
                or self.faulted
                or self.closing.is_set()
            ):
                return GoalResponse.REJECT

            if (
                self.commands.get_subscription_count() != 1
                or self.results.get_publisher_count() != 1
                or not self.status_client.service_is_ready()
            ):
                return GoalResponse.REJECT

            self.busy = True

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
            "args": {
                "target_id": request_id
            },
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

    def read_status(self, timeout=0.5):

        future = self.status_client.call_async(
            Trigger.Request()
        )

        ready = Event()
        future.add_done_callback(
            lambda _: ready.set()
        )

        if not ready.wait(timeout):

            self.status_client.remove_pending_request(
                future
            )

            raise RuntimeError("Status timeout")

        response = future.result()

        if not response.success:
            raise RuntimeError(response.message)

        return json.loads(response.message)

    @staticmethod
    def width(status):

        q1, q2 = status["gripper_joint_positions_m"]

        return float(q1 - q2)

    def publish_feedback(
        self, goal_handle, position, reached=False
    ):

        feedback = GripperCommand.Feedback()

        feedback.position = float(position)

        # Physical gripping force is not measured.
        feedback.effort = float("nan")

        feedback.stalled = False
        feedback.reached_goal = bool(reached)

        goal_handle.publish_feedback(feedback)

    def execute(self, goal_handle):

        result = GripperCommand.Result()

        result.position = float("nan")
        result.effort = float("nan")
        result.stalled = False
        result.reached_goal = False

        target = float(
            goal_handle.request.command.position
        )

        request_id = uuid4().hex

        submitted = False
        confirmed = False
        cancel_sent = False

        try:

            status = self.read_status(timeout=3)

            result.position = self.width(status)

            if goal_handle.is_cancel_requested:

                goal_handle.canceled()
                return result

            if (
                status["state"] != "IDLE"
                or status["current_target"] is not None
                or status["held_color"] is not None
                or self.closing.is_set()
            ):
                raise RuntimeError(
                    "Robot busy, stopped or carrying payload"
                )

            with self.lock:

                self.request_id = request_id
                self.reply = None
                self.done.clear()

            self.publish_command({
                "id": request_id,
                "op": "set_gripper",
                "args": {
                    "width_m": target,
                    "color": None,
                },
                "timeout_s": 10,
            })

            submitted = True

            deadline = time.monotonic() + 10

            while not self.done.wait(0.05):

                now = time.monotonic()

                if (
                    goal_handle.is_cancel_requested
                    or self.closing.is_set()
                    or now >= deadline
                ) and not cancel_sent:

                    self.cancel_command(request_id)
                    cancel_sent = True
                    deadline = now + 5

                if cancel_sent and now >= deadline:
                    raise RuntimeError(
                        "Cancellation not confirmed"
                    )

                try:

                    status = self.read_status()

                    task = status["current_target"] or {}

                    if task.get("id") == request_id:

                        result.position = self.width(status)

                        self.publish_feedback(
                            goal_handle,
                            result.position
                        )

                except Exception as exc:

                    self.get_logger().warning(str(exc))

            with self.lock:
                reply = self.reply

            confirmed = True

            self.get_logger().info(
                json.dumps(reply, ensure_ascii=False)
            )

            if reply.get("success"):

                result.position = float(
                    reply["actual_width_m"]
                )

                result.reached_goal = bool(
                    reply["reached_goal"]
                    and abs(result.position - target)
                    <= WIDTH_TOL
                )

            else:

                try:
                    result.position = self.width(
                        self.read_status()
                    )
                except Exception:
                    result.position = float("nan")

            self.publish_feedback(
                goal_handle,
                result.position,
                result.reached_goal
            )

            if goal_handle.is_cancel_requested:

                goal_handle.canceled()

            elif (
                reply.get("success")
                and result.reached_goal
                and not cancel_sent
            ):
                goal_handle.succeed()

            else:

                goal_handle.abort()

            return result

        except Exception as exc:

            self.get_logger().error(str(exc))

            if submitted and not confirmed:

                with self.lock:
                    self.faulted = True

                self.cancel_command(request_id)

            if goal_handle.is_active:
                goal_handle.abort()

            return result

        finally:

            with self.lock:

                self.busy = False
                self.request_id = None


def main():

    configure_local_rgbd()

    rclpy.init(
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = GripperServer()

    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)

    try:

        executor.spin()

    except KeyboardInterrupt:

        node.closing.set()

        deadline = time.monotonic() + 7

        while node.busy and time.monotonic() < deadline:

            executor.spin_once(timeout_sec=0.1)

    finally:

        executor.shutdown()

        node.server.destroy()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
