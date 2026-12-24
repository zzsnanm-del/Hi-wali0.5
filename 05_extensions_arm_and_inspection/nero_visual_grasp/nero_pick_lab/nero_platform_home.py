#!/usr/bin/env python3
"""Plan and execute Home through the same MoveIt path as pick_place."""
import rclpy
from moveit_msgs.msg import Constraints, JointConstraint
from moveit_msgs.srv import GetMotionPlan

from nero_client import NeroClient
from pick_place import CFG, PickPlace


def home(node, robot):
    state, _, status = node.pp_state(robot)
    if status['held_color']:
        raise RuntimeError('夹爪持有方块，不能执行 Home')
    angles = CFG['home_rad']
    if max(abs(a - b) for a, b in zip(angles, status['joints_rad'])) <= .003:
        print('已在 Home')
        return
    request = GetMotionPlan.Request()
    motion = request.motion_plan_request
    motion.group_name = 'arm'
    motion.start_state = state
    motion.allowed_planning_time = 8.0
    motion.num_planning_attempts = 5
    motion.max_velocity_scaling_factor = .2
    motion.max_acceleration_scaling_factor = .2
    motion.goal_constraints = [Constraints(joint_constraints=[
        JointConstraint(joint_name=f'joint{i}', position=angle, tolerance_above=.001,
                        tolerance_below=.001, weight=1.0)
        for i, angle in enumerate(angles, 1)
    ])]
    result = node.call(node.motion_client, request).motion_plan_response
    if result.error_code.val != 1:
        raise RuntimeError(f'MoveIt Home 规划失败，错误码 {result.error_code.val}')
    node.pp_execute(result.trajectory, robot)
    _, _, status = node.pp_state(robot)
    error = max(abs(a - b) for a, b in zip(angles, status['joints_rad']))
    if error > .01:
        raise RuntimeError(f'Home 关节最大误差 {error:.4f} rad')
    print(f'Home 完成，关节最大误差 {error:.4f} rad')


def main():
    rclpy.init()
    node = PickPlace('red')
    try:
        with NeroClient() as robot:
            home(node, robot)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
