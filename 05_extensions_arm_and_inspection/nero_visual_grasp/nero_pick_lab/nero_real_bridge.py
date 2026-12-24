#!/usr/bin/env python3
"""Domain 0 subscriber. The only outbound application data is a private stdout pipe."""
import base64
import json
from pathlib import Path
import os
import subprocess
import sys
import time

from agx_arm_msgs.msg import AgxArmStatus, GripperStatus
from geometry_msgs.msg import PoseStamped
import rclpy
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from rclpy.parameter import parameter_value_to_python
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from sensor_msgs.msg import JointState

DOMAIN = 109
NS = '/nero_real'
SOURCE = '/agx_arm_ctrl_single_node'
TOPICS = {
    '/feedback/joint_states': JointState,
    '/feedback/tcp_pose': PoseStamped,
    '/feedback/arm_status': AgxArmStatus,
    '/feedback/gripper_status': GripperStatus,
}
JOINTS = [f'joint{i}' for i in range(1, 8)]
STATE_FILE = Path(str(Path.home() / 'nero_follow_v2/control/active_state.json'))
TELEOP = str(Path.home() / 'nero_vla/src/nero_vla/robot/official_teleop.py')
ADAPTERS = {key: os.environ["NERO_" + key.upper() + "_SERIAL"] for key in ("can0","can1")}
EXPECTED = {'arm_type': 'nero', 'can_port': 'can0', 'effector_type': 'agx_gripper',
            'tcp_offset': [0.0] * 6}
MAX_AGE = .5


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def teleop_state():
    state = json.loads(STATE_FILE.read_text())
    pid = state['pid']
    if not isinstance(pid, int) or pid <= 1:
        raise ValueError('持位进程 PID 无效')
    args = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
    if TELEOP not in args or not 0 <= time.time_ns() - state['wall_ns'] < 1_500_000_000:
        raise ValueError('没有新鲜的本机官方遥操作状态')
    for flag, channel in (('--exec-channel', 'can0'), ('--leader-channel', 'can1')):
        if flag not in args or args[args.index(flag) + 1] != channel:
            raise ValueError(f'本机遥操作进程的 {flag} 不符')
    return state


def verify_adapters():
    for interface, serial in ADAPTERS.items():
        props = subprocess.check_output(
            ['udevadm', 'info', '-q', 'property', '-p', f'/sys/class/net/{interface}'],
            text=True, timeout=2)
        if f'ID_SERIAL_SHORT={serial}' not in props.splitlines():
            raise RuntimeError(f'{interface} USB-CAN 序列号不符')


class Observer:
    def __init__(self, node):
        self.node = node
        self.latest = {}
        for topic, kind in TOPICS.items():
            node.create_subscription(kind, topic, self.receiver(topic), qos_profile_sensor_data)
        self.parameters = node.create_client(GetParameters, f'{SOURCE}/get_parameters')

    def receiver(self, topic):
        def receive(message, info):
            # For headerless arm status, DDS publish time is useful for rejecting
            # queued messages but cannot prove freshness of the underlying CAN sample.
            sent = info['source_timestamp']
            if not hasattr(message, 'header') and not 0 <= time.time_ns() - sent <= MAX_AGE * 1e9:
                return
            if hasattr(message, 'header'):
                age = (time.time_ns() - stamp_ns(message)) / 1e9
                if not 0 <= age <= MAX_AGE:
                    return
                previous = self.latest.get(topic)
                if previous and stamp_ns(message) <= stamp_ns(previous[0]):
                    return
            self.latest[topic] = (message, time.monotonic())
        return receive

    def endpoints(self):
        names = self.node.get_node_names_and_namespaces()
        gids = {}
        problems = []
        if names.count((SOURCE[1:], '/')) != 1:
            problems.append(f'{SOURCE} 节点数量 {names.count((SOURCE[1:], "/"))}，预期为 1')
        for topic, kind in TOPICS.items():
            publishers = self.node.get_publishers_info_by_topic(topic)
            expected_type = f'{kind.__module__.split(".")[0]}/msg/{kind.__name__}'
            sources = [(pub.node_namespace, pub.node_name, pub.topic_type) for pub in publishers]
            if sources != [('/', SOURCE[1:], expected_type)]:
                problems.append(f'{topic} 实际发布者 {sources}，预期为 {SOURCE} ({expected_type})')
                continue
            gids[topic] = bytes(publishers[0].endpoint_gid)
        if problems:
            return None, '；'.join(problems)
        # All four writers must belong to the same Fast DDS participant.
        prefixes = {gid[:12] for gid in gids.values()}
        if len(prefixes) != 1 or not any(next(iter(prefixes))):
            return None, '四路反馈发布者不是同一 Fast DDS participant'
        return gids, ''

    def identify(self):
        deadline = time.monotonic() + 12
        stable_since = None
        candidate = None
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=.04)
            now = time.monotonic()
            gids, issue = self.endpoints()
            if gids is None or not self.parameters.service_is_ready():
                stable_since = None
                continue
            if stable_since is None or candidate != gids:
                candidate, stable_since = gids, now
            elif now - stable_since >= .5:
                break
        else:
            raise RuntimeError(f'Domain 0 反馈来源未通过核验：{issue or "端点尚未稳定或只读参数服务不可用"}')
        state = teleop_state()
        verify_adapters()
        # Fast DDS 2.14 stores the low 16 PID bits in GUID prefix bytes 4–5.
        # Combine this check with the local PID/session, unique graph endpoints
        # and read-only parameters. This is an identity sanity check, not DDS security.
        prefix = next(iter(gids.values()))
        if prefix[:2] != b'\x01\x0f' or int.from_bytes(prefix[4:6], 'little') != (state['pid'] & 0xffff):
            raise RuntimeError('反馈 Fast DDS GUID 与本机遥操作 PID 不符')
        future = self.parameters.call_async(GetParameters.Request(names=list(EXPECTED)))
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=3)
        if not future.done():
            raise RuntimeError('只读 GetParameters 超时')
        values = list(map(parameter_value_to_python, future.result().values))
        if values != list(EXPECTED.values()) or self.endpoints()[0] != gids:
            raise RuntimeError('NERO/can0/夹爪/法兰配置不符，或反馈端点已变化')
        self.latest.clear()
        return gids, (state['pid'], state['session'])

    def run(self):
        gids, identity = self.identify()
        next_check = 0.
        previous = {}
        while rclpy.ok():
            until = time.monotonic() + .04
            while (remaining := until - time.monotonic()) > 0:
                rclpy.spin_once(self.node, timeout_sec=remaining)
            current, issue = self.endpoints()
            if current != gids:
                raise RuntimeError(f'Domain 0 反馈来源发生变化，桥接已断开：{issue or "DDS 端点标识变化"}')
            now = time.monotonic()
            if now >= next_check:
                state = teleop_state()
                if (state['pid'], state['session']) != identity:
                    raise RuntimeError('本机遥操作会话已变化，桥接已断开')
                verify_adapters()
                next_check = now + 2
            batch = {}
            for topic, (msg, received) in self.latest.items():
                if now - received > MAX_AGE or previous.get(topic) == received:
                    continue
                previous[topic] = received
                batch[topic] = [received, base64.b64encode(serialize_message(msg)).decode('ascii')]
            if batch:
                print(json.dumps(batch, separators=(',', ':')), flush=True)


def main():
    if (os.environ.get('ROS_DOMAIN_ID'), os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE'),
            os.environ.get('RMW_IMPLEMENTATION')) != ('0', 'SUBNET', 'rmw_fastrtps_cpp'):
        raise SystemExit('请通过 nero_real.sh 启动只读反馈桥')
    rclpy.init(args=[], domain_id=0)
    node = Node('nero_real_feedback_reader', namespace=NS, start_parameter_services=False,
                enable_rosout=False, use_global_arguments=False,
                cli_args=['--ros-args', '--disable-rosout-logs', '--disable-external-lib-logs'])
    # Jazzy Node creates an unused parameter-event publisher by default.
    for publisher in list(node.publishers):
        node.destroy_publisher(publisher)
    try:
        Observer(node).run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f'状态桥接退出: {exc}', file=sys.stderr, flush=True)
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
