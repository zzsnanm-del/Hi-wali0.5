#!/usr/bin/env python3

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import OpaqueFunction
from launch_ros.actions import Node


PACKAGE_PATH = Path(
    get_package_share_directory("agx_arm_moveit")
)

sys.path.insert(0, str(PACKAGE_PATH / "launch"))

from _moveit_config_builder import (
    declare_common_args,
    build_moveit_config,
)


JOINT_TOPIC = "/nero_lab/moveit_joint_states"


def get_root_link(robot):

    links = {
        link.get("name")
        for link in robot.findall("link")
    }

    children = {
        joint.find("child").get("link")
        for joint in robot.findall("joint")
    }

    roots = links - children

    if len(roots) != 1:
        raise RuntimeError(
            f"Unexpected URDF roots: {roots}"
        )

    return next(iter(roots))


def normalize_model_frame(config):

    robot = ET.fromstring(
        config.robot_description["robot_description"]
    )

    root = get_root_link(robot)

    print("[NERO] Original URDF root:", root)

    if root == "world":

        outgoing = [
            joint for joint in robot.findall("joint")
            if joint.find("parent").get("link") == "world"
        ]

        if len(outgoing) != 1:
            raise RuntimeError(
                "Unexpected world joint structure"
            )

        joint = outgoing[0]

        if (
            joint.get("type") != "fixed"
            or joint.find("child").get("link") != "base_link"
        ):
            raise RuntimeError(
                "Expected fixed world -> base_link"
            )

        origin = joint.find("origin")

        if origin is not None:
            for key in ("xyz", "rpy"):
                values = [
                    float(x) for x in
                    origin.get(key, "0 0 0").split()
                ]

                if len(values) != 3 or any(
                    not abs(x) < 1e-8 for x in values
                ):
                    raise RuntimeError(
                        "Original world joint is not identity"
                    )

        world = robot.find("link[@name='world']")

        if len(world):
            raise RuntimeError(
                "World link contains additional elements"
            )

        robot.remove(joint)
        robot.remove(world)

        print("[NERO] Removed redundant world joint")

    if get_root_link(robot) != "base_link":
        raise RuntimeError(
            "Expected base_link as model root"
        )

    config.robot_description["robot_description"] = (
        ET.tostring(robot, encoding="unicode")
    )

    semantic = ET.fromstring(
        config.robot_description_semantic[
            "robot_description_semantic"
        ]
    )

    for joint in semantic.findall("virtual_joint"):

        if (
            joint.get("type") == "fixed"
            and joint.get("parent_frame") == "world"
            and joint.get("child_link") in (
                "base_link", "world"
            )
        ):
            semantic.remove(joint)

            print("[NERO] Removed redundant virtual joint")
        else:
            raise RuntimeError(
                "Unexpected SRDF virtual joint"
            )

    config.robot_description_semantic[
        "robot_description_semantic"
    ] = ET.tostring(
        semantic, encoding="unicode"
    )

    print("[NERO] Final model root: base_link")


def launch_setup(context):

    config = build_moveit_config(context)

    normalize_model_frame(config)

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
            config.to_dict(),
            {
                "allow_trajectory_execution": False,
                "moveit_manage_controllers": False,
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
