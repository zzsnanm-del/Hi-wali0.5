#!/usr/bin/env python3

import runpy
from pathlib import Path

from launch import LaunchDescription
from launch.actions import OpaqueFunction
from launch_ros.actions import Node


ROOT = Path(__file__).resolve().parent

# Reuse the previously verified robot model configuration.
original = runpy.run_path(
    str(ROOT / "mujoco_moveit.launch.py")
)

PACKAGE_PATH = original["PACKAGE_PATH"]
declare_common_args = original["declare_common_args"]
build_moveit_config = original["build_moveit_config"]
normalize_model_frame = original["normalize_model_frame"]

JOINT_TOPIC = "/nero_lab/moveit_joint_states"


def launch_setup(context):

    config = build_moveit_config(context)

    normalize_model_frame(config)

    params = config.to_dict()

    # Replace the original controller configuration.
    params["moveit_controller_manager"] = (
        "moveit_simple_controller_manager/"
        "MoveItSimpleControllerManager"
    )

    params["moveit_simple_controller_manager"] = {
        "controller_names": [
            "nero_sim_arm_controller"
        ],
        "nero_sim_arm_controller": {
            "type": "FollowJointTrajectory",
            "action_ns": "follow_joint_trajectory",
            "default": True,
            "joints": [
                f"joint{i}" for i in range(1, 8)
            ],
        },
    }


    controllers = params["moveit_simple_controller_manager"]

    controllers["controller_names"].append(
        "nero_sim_gripper_controller"
    )

    controllers["nero_sim_gripper_controller"] = {
        "type": "GripperCommand",
        "action_ns": "gripper_cmd",
        "default": True,
        "joints": ["gripper"],
        "command_joint": "gripper",
        "max_effort": 0.0,
        "allow_failure": False,
    }

    params["allow_trajectory_execution"] = True
    params["moveit_manage_controllers"] = False

    params["trajectory_execution"] = {
        "allowed_execution_duration_scaling": 2.0,
        "allowed_goal_duration_margin": 3.0,
        "allowed_start_tolerance": 0.01,
        "execution_duration_monitoring": True,
    }

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[config.robot_description],
        remappings=[
            ("joint_states", JOINT_TOPIC)
        ],
    )

    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        name="move_group",
        output="screen",
        parameters=[
            params,
            {
                "publish_robot_description_semantic": True,
                "publish_planning_scene": True,
                "publish_geometry_updates": True,
                "publish_state_updates": True,
                "publish_transforms_updates": True,
            },
        ],
        remappings=[
            ("joint_states", JOINT_TOPIC)
        ],
    )

    world_to_base = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="nero_world_to_base",
        arguments=[
            "--x", "0",
            "--y", "0",
            "--z", "0",
            "--qx", "0",
            "--qy", "0",
            "--qz", "1",
            "--qw", "0",
            "--frame-id", "world",
            "--child-frame-id", "base_link",
        ],
        output="screen",
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz",
        output="screen",
        arguments=[
            "-d",
            str(PACKAGE_PATH / "config/moveit.rviz"),
        ],
        parameters=[
            config.robot_description,
            config.robot_description_semantic,
            config.robot_description_kinematics,
            config.planning_pipelines,
            config.joint_limits,
        ],
        remappings=[
            ("joint_states", JOINT_TOPIC)
        ],
    )

    return [
        world_to_base,
        robot_state_publisher,
        move_group,
        rviz,
    ]


def generate_launch_description():

    return LaunchDescription([
        *declare_common_args(),
        OpaqueFunction(function=launch_setup),
    ])
