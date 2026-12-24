"""Reuse the simulation execution launch without opening RViz."""
from pathlib import Path
import runpy

from launch import LaunchDescription
from launch.actions import OpaqueFunction

original = runpy.run_path(str(Path(__file__).with_name('mujoco_moveit_execute.launch.py')))


def setup(context):
    return original['launch_setup'](context)[:3]


def generate_launch_description():
    return LaunchDescription([*original['declare_common_args'](), OpaqueFunction(function=setup)])
