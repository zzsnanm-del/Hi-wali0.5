import argparse
import time

import rclpy

from rclpy.action import ActionClient
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from action_msgs.msg import GoalStatus

from nero_client import NeroClient
from dds_transport import configure_local_rgbd


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--cancel", action="store_true")
    args = parser.parse_args()

    configure_local_rgbd()

    with NeroClient() as robot:

        status = robot.status()

        if status["state"] != "IDLE":
            raise RuntimeError("Robot is not IDLE")

        if max(map(abs, status["joint_velocity_rad_s"])) > 0.01:
            raise RuntimeError("Robot is not stationary")

        q = status["joints_rad"]

    rclpy.init()

    node = rclpy.create_node("nero_action_test")

    client = ActionClient(
        node,
        FollowJointTrajectory,
        "/nero_sim_arm_controller/follow_joint_trajectory"
    )

    def wait(future, timeout):

        rclpy.spin_until_future_complete(
            node, future, timeout_sec=timeout
        )

        if not future.done():
            raise RuntimeError("Action communication timeout")

        return future.result()

    def feedback(msg):

        print(
            "Tracking error:",
            max(map(abs, msg.feedback.error.positions))
        )

    try:

        if not client.wait_for_server(timeout_sec=5):
            raise RuntimeError("Action server unavailable")

        goal = FollowJointTrajectory.Goal()

        goal.trajectory.joint_names = [
            f"joint{i}" for i in range(1, 8)
        ]

        for seconds in (0, 5 if args.cancel else 1):

            p = JointTrajectoryPoint()
            p.positions = q
            p.velocities = [0.0] * 7
            p.accelerations = [0.0] * 7
            p.time_from_start.sec = seconds

            goal.trajectory.points.append(p)

        handle = wait(
            client.send_goal_async(
                goal, feedback_callback=feedback
            ),
            5
        )

        if not handle.accepted:
            raise RuntimeError("Goal rejected")

        print("Goal accepted")

        result_future = handle.get_result_async()

        if args.cancel:

            start = time.monotonic()

            while time.monotonic() - start < 0.5:
                rclpy.spin_once(node, timeout_sec=0.05)

            reply = wait(handle.cancel_goal_async(), 5)
            print("Cancel response:", reply)

        wrapped = wait(result_future, 100)

        print("Action status:", wrapped.status)
        print("Result code:", wrapped.result.error_code)
        print("Result:", wrapped.result.error_string)

        if args.cancel:

            assert wrapped.status == GoalStatus.STATUS_CANCELED

            print("PASS: Action cancellation")

        else:

            assert wrapped.status == GoalStatus.STATUS_SUCCEEDED
            assert wrapped.result.error_code == 0

            print("PASS: FollowJointTrajectory")

    finally:

        client.destroy()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
