import json
import time

from nero_client import NeroClient


def show(result):

    print(json.dumps(
        result, indent=2, ensure_ascii=False
    ))

    if not result["success"]:
        raise RuntimeError("Gripper command failed")


with NeroClient() as robot:

    status = robot.status()

    assert status["state"] == "IDLE"
    assert status["held_color"] is None

    initial_joints = status["joints_rad"]

    print("\n===== 张开夹爪：72 mm =====")
    show(robot.open_gripper())
    time.sleep(1)

    print("\n===== 闭合夹爪：22 mm =====")
    show(robot.close_gripper())
    time.sleep(1)

    print("\n===== 指定开度：50 mm =====")
    show(robot.set_gripper(0.050))
    time.sleep(1)

    print("\n===== 恢复张开：72 mm =====")
    show(robot.open_gripper())

    status = robot.status()

    arm_error = max(
        abs(a-b)
        for a, b in zip(
            initial_joints,
            status["joints_rad"]
        )
    )

    print("\n===== 最终状态 =====")
    print("State:", status["state"])
    print("Arm drift (rad):", arm_error)
    print("Fingers:", status["gripper_joint_positions_m"])

    assert status["state"] == "IDLE"
    assert arm_error < 0.005

    print("PASS: Independent gripper control")
