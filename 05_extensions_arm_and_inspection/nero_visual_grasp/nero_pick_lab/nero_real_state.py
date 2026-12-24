"""Display and validate isolated NERO feedback; no hardware interfaces."""
from collections import deque
import math
import time

from nero_real_bridge import JOINTS, MAX_AGE, stamp_ns, teleop_state

JOINT_TOPIC = '/feedback/joint_states'
TCP_TOPIC = '/feedback/tcp_pose'
ARM_TOPIC = '/feedback/arm_status'
GRIPPER_TOPIC = '/feedback/gripper_status'


def joint_values(message):
    expected = set(JOINTS) | {'gripper'}
    if (len(message.name) != len(expected) or set(message.name) != expected
            or len(message.position) != len(expected)
            or not all(map(math.isfinite, message.position))):
        raise ValueError('真实关节反馈不完整或无效')
    return dict(zip(message.name, message.position))


def pose_values(pose):
    p, q = pose.position, pose.orientation
    xyz = (p.x, p.y, p.z)
    xyzw = (q.x, q.y, q.z, q.w)
    norm = math.hypot(*xyzw)
    if not all(map(math.isfinite, (*xyz, *xyzw))) or abs(norm - 1.) > .02:
        raise ValueError('位姿数据或四元数无效')
    return xyz, tuple(v / norm for v in xyzw)


class Feedback:
    def __init__(self):
        self.history = {topic: deque(maxlen=60) for topic in
                        (JOINT_TOPIC, TCP_TOPIC, ARM_TOPIC, GRIPPER_TOPIC)}

    def record(self, topic, message, received):
        if topic == JOINT_TOPIC:
            joint_values(message)
        elif topic == TCP_TOPIC:
            if message.header.frame_id not in ('', 'base_link'):
                raise ValueError('SDK 法兰反馈 frame_id 不符合当前配置')
            pose_values(message.pose)
        self.history[topic].append((received, message))

    def fresh(self, topic):
        samples = self.history[topic]
        if not samples:
            return None
        received, msg = samples[-1]
        if not 0 <= time.monotonic() - received <= MAX_AGE:
            return None
        if hasattr(msg, 'header') and not 0 <= (time.time_ns() - stamp_ns(msg)) / 1e9 <= MAX_AGE:
            return None
        return msg

    def joint_state(self):
        joints = self.fresh(JOINT_TOPIC)
        if joints is None:
            raise RuntimeError('真实关节反馈缺失或陈旧，已拒绝请求')
        return joints

    def fk_pair(self):
        pose = self.fresh(TCP_TOPIC)
        if pose is None:
            raise RuntimeError('法兰反馈缺失或陈旧')
        self.joint_state()
        samples = self.history[JOINT_TOPIC]
        received, joints = min(samples, key=lambda sample: abs(stamp_ns(sample[1]) - stamp_ns(pose)))
        skew = abs(stamp_ns(joints) - stamp_ns(pose)) / 1e9
        if skew > .03 or time.monotonic() - received > MAX_AGE:
            raise RuntimeError('找不到时间差不超过 30 ms 的关节/法兰反馈')
        return joints, pose, skew

    def display(self):
        for topic, samples in self.history.items():
            msg = self.fresh(topic)
            if msg is None:
                print(f'{topic}  UNKNOWN（缺失或陈旧）')
                continue
            first, last = samples[0][0], samples[-1][0]
            rate = f'{(len(samples)-1)/(last-first):.1f} Hz' if last > first else 'UNKNOWN'
            arrival = (time.monotonic() - last) * 1000
            source = (f'{(time.time_ns()-stamp_ns(msg))/1e6:.0f} ms'
                      if hasattr(msg, 'header') else 'UNKNOWN（消息无 Header）')
            print(f'{topic}  转发 {rate} | 接收年龄 {arrival:.0f} ms | 源时间戳年龄 {source}')
        if (msg := self.fresh(JOINT_TOPIC)) is not None:
            velocity = dict(zip(msg.name, msg.velocity))
            positions = joint_values(msg)
            for name in JOINTS:
                vel = velocity.get(name, math.nan)
                speed = f'{vel:+.4f} rad/s' if math.isfinite(vel) else 'UNKNOWN'
                print(f'  {name} {positions[name]:+.4f} rad  {speed}')
        if (msg := self.fresh(TCP_TOPIC)) is not None:
            xyz, quat = pose_values(msg.pose)
            print('  SDK 法兰（TCP 偏移为零） XYZ m', fmt(xyz), 'XYZW', fmt(quat))
        if (msg := self.fresh(GRIPPER_TOPIC)) is not None:
            width = f'{msg.width:.4f} m' if math.isfinite(msg.width) else 'UNKNOWN'
            force = f'{msg.force:+.3f} N' if math.isfinite(msg.force) else 'UNKNOWN'
            print(f'  夹爪宽 {width}  力 {force}  夹爪使能 {msg.driver_enable_status}')
            print('  夹爪状态', {k: getattr(msg, k) for k in ('voltage_too_low', 'motor_overheating',
                  'driver_overcurrent', 'driver_overheating', 'sensor_status', 'driver_error_status')})
        if (msg := self.fresh(ARM_TOPIC)) is not None:
            mode = 'CAN(1)' if msg.ctrl_mode == 1 else f'代码 {msg.ctrl_mode}'
            print(f'  控制模式 {mode}  运动模式代码 {msg.mode_feedback}  '
                  f'arm_status={msg.arm_status}  err_status={msg.err_status}  motion_status={msg.motion_status}')
            print('  关节限位', list(msg.joint_angle_limit) or 'UNKNOWN',
                  '通信标志', list(msg.communication_status_joint) or 'UNKNOWN')
        try:
            health = teleop_state()['health']['drivers']
        except (OSError, ValueError, LookupError, TypeError):
            health = {}
        enabled = []
        for i in range(1, 8):
            value = health.get(str(i), {}).get('enabled')
            enabled.append('ON' if value is True else 'OFF' if value is False else 'UNKNOWN')
        print('七轴使能', ' '.join(enabled), '来源: 本机同事遥操作状态文件（检查 PID 与新鲜度）')


def fmt(values):
    return '[' + ', '.join(f'{value:.4f}' for value in values) + ']'
