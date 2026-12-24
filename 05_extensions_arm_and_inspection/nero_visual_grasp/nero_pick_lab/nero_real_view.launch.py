"""Official NERO geometry with motion planning services and display-only RViz."""
import os
from pathlib import Path
from xml.etree import ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node
import xacro
import yaml


def load_yaml(path):
    return yaml.safe_load(path.read_text())


def generate_launch_description():
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE')) != ('109', 'LOCALHOST'):
        raise RuntimeError('请通过 nero_real.sh 在本机 Domain 109 启动')
    config = Path(get_package_share_directory('agx_arm_moveit')) / 'config'
    mappings = {'arm_type': 'nero', 'effector_type': 'agx_gripper', 'revo2_type': 'left',
                'tcp_offset_xyz': '0 0 0', 'tcp_offset_rpy': '0 0 0'}
    urdf = ET.fromstring(xacro.process_file(str(config / 'agx_arm.urdf.xacro'),
                                            mappings=mappings).toxml())
    for hardware in urdf.findall('ros2_control'):
        urdf.remove(hardware)
    description = {'robot_description': ET.tostring(urdf, encoding='unicode')}
    semantic = {'robot_description_semantic': xacro.process_file(
        str(config / 'agx_arm.srdf.xacro'), mappings=mappings).toxml()}
    ompl = load_yaml(Path(get_package_share_directory('moveit_configs_utils')) /
                     'default_configs/ompl_planning.yaml')
    # The console publishes the only trajectory display topic explicitly.
    ompl['response_adapters'].remove('default_planning_response_adapters/DisplayMotionPath')
    planning = {
        'robot_description_kinematics': load_yaml(config / 'kinematics.yaml'),
        'robot_description_planning': load_yaml(config / 'joint_limits.yaml'),
        'planning_pipelines': ['ompl'], 'default_planning_pipeline': 'ompl', 'ompl': ompl,
        'allow_trajectory_execution': False,
        'disable_capabilities': ' '.join((
            'move_group/MoveGroupExecuteTrajectoryAction',
            'move_group/MoveGroupExecuteService',
            'move_group/MoveGroupMoveAction',
        )),
    }
    common = dict(namespace='nero_real', output='screen')
    remap = [('joint_states', '/nero_real/feedback/joint_states')]
    nodes = [
        Node(package='robot_state_publisher', executable='robot_state_publisher', name='state_publisher',
             parameters=[description, {'publish_frequency': 25.0}], remappings=remap, **common),
        Node(package='moveit_ros_move_group', executable='move_group', name='move_group',
             parameters=[description, semantic, planning], remappings=remap, **common),
        Node(package='rviz2', executable='rviz2', name='viewer',
             arguments=['-d', str(Path(__file__).with_name('nero_real.rviz'))],
             parameters=[description, semantic], **common),
    ]
    return LaunchDescription([
        *(RegisterEventHandler(OnProcessExit(target_action=node, on_exit=[
            EmitEvent(event=Shutdown(reason='NERO real view process exited'))
        ])) for node in nodes),
        *nodes,
    ])
