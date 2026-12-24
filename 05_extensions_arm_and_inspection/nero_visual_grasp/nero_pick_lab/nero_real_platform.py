#!/usr/bin/env python3
"""Isolated console for live feedback, diagnostic FK and plan preview."""
import argparse
import base64
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import select
import signal
import subprocess
import sys
import time

from geometry_msgs.msg import Pose
from moveit_msgs.msg import (Constraints, DisplayTrajectory, JointConstraint, OrientationConstraint,
                             PositionConstraint, RobotState)
from moveit_msgs.srv import GetMotionPlan, GetPositionFK
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import deserialize_message
from rclpy.signals import SignalHandlerOptions
from shape_msgs.msg import SolidPrimitive

from nero_platform import Processes
from nero_real_bridge import DOMAIN, JOINTS, MAX_AGE, NS, TOPICS, stamp_ns
from nero_real_state import Feedback, JOINT_TOPIC, fmt, joint_values, pose_values

ROOT = Path(__file__).resolve().parent
RUN = ROOT / '.runtime' / 'real'
HELP = '''i                           查看真机状态
f                           对照真实法兰反馈与 MoveIt FK
p joints q1 q2 q3 q4 q5 q6 q7  预览关节目标（rad）
p pose x y z qx qy qz qw      预览法兰目标（base_link，m 和 XYZW）
q / Ctrl+C                  退出本次观察与规划
help                        显示帮助'''
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def ensure_domain_available():
    # Check the full default RTPS port block before creating any Domain 109 participant.
    first = 7400 + 250 * DOMAIN
    endpoints = subprocess.check_output(['ss', '-Huan'], text=True, timeout=3)
    for line in endpoints.splitlines():
        local = line.split()[3].rsplit(':', 1)[-1]
        if local.isdecimal() and first <= int(local) < first + 250:
            raise RuntimeError(f'Domain {DOMAIN} 默认 DDS UDP 端口段已被占用（{local}）')
    for path in Path('/proc').glob('[0-9]*/environ'):
        try:
            environ = path.read_bytes().split(b'\0')
        except OSError:
            continue
        if f'ROS_DOMAIN_ID={DOMAIN}'.encode() in environ:
            raise RuntimeError(f'Domain {DOMAIN} 已有本机进程 PID {path.parent.name}')


def environment():
    env = os.environ.copy()
    for key in ('ROS_LOCALHOST_ONLY', 'ROS_STATIC_PEERS', 'ROS_DISCOVERY_SERVER', 'ROS_SUPER_CLIENT',
                'FASTDDS_DEFAULT_PROFILES_FILE', 'FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_ENVIRONMENT_FILE',
                'RMW_FASTRTPS_USE_QOS_FROM_XML',
                'ROS_SECURITY_ENABLE', 'ROS_SECURITY_STRATEGY', 'ROS_SECURITY_KEYSTORE',
                'OVERRIDE_LAUNCH_PROCESS_OUTPUT'):
        env.pop(key, None)
    env.update(ROS_DOMAIN_ID=str(DOMAIN), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
               RMW_IMPLEMENTATION='rmw_fastrtps_cpp', FASTDDS_BUILTIN_TRANSPORTS='UDPv4',
               SKIP_DEFAULT_XML='1', PYTHONUNBUFFERED='1', ROS_HOME=str(RUN / 'ros'),
               ROS_LOG_DIR=str(RUN / 'log'), TMPDIR=str(RUN / 'tmp'),
               XDG_CACHE_HOME=str(RUN / 'cache'), XDG_CONFIG_HOME=str(RUN / 'config'),
               XDG_DATA_HOME=str(RUN / 'data'), __GL_SHADER_DISK_CACHE='0',
               ROS_LOG_DISABLE_EXTERNAL_LIB='1')
    for key in ('ROS_HOME', 'ROS_LOG_DIR', 'TMPDIR', 'XDG_CACHE_HOME', 'XDG_CONFIG_HOME', 'XDG_DATA_HOME'):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


class ViewProcesses(Processes):
    def start(self, name, argv, *, env, pipe=False):
        self.starting = True
        try:
            if self.interrupted:
                raise KeyboardInterrupt
            path = RUN / f'{name}.log'
            with path.open('w') as log:
                process = subprocess.Popen(
                    argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stderr=log,
                    stdout=subprocess.PIPE if pipe else log, start_new_session=True)
                self.owned.append(process)
                self.stack[name] = process
        finally:
            self.starting = False
        if self.interrupted:
            raise KeyboardInterrupt
        return process

    def failure(self, name):
        path = RUN / f'{name}.log'
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 4096))
            lines = stream.read().decode(errors='replace').strip().splitlines()
        detail = f' · {lines[-1]}' if lines else ''
        return RuntimeError(f'{name} 已退出（{self.stack[name].returncode if self.stack[name].returncode is not None else '管道关闭'}）{detail}，日志 {path}')

    def check(self):
        for name, process in self.stack.items():
            if process.poll() is not None:
                raise self.failure(name)


class Console:
    def __init__(self, node, processes, stream):
        self.node, self.processes, self.stream = node, processes, stream
        self.data = b''
        self.feedback = Feedback()
        self.was_live = False
        self.publishers = {topic: node.create_publisher(kind, NS + topic, 1)
                           for topic, kind in TOPICS.items()}
        self.preview = node.create_publisher(
            DisplayTrajectory, NS + '/display_planned_path',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.fk = node.create_client(GetPositionFK, NS + '/compute_fk')
        self.plan = node.create_client(GetMotionPlan, NS + '/plan_kinematic_path')

    def pump(self, timeout=.05):
        self.processes.check()
        if select.select([self.stream], [], [], timeout)[0]:
            chunk = os.read(self.stream.fileno(), 16384)
            if not chunk:
                try:
                    self.processes.stack['bridge'].wait(timeout=.3)
                except subprocess.TimeoutExpired:
                    pass
                raise self.processes.failure('bridge')
            lines = (self.data + chunk).split(b'\n')
            self.data = lines.pop()
            if len(self.data) > 16384:
                raise RuntimeError('反馈报文过长')
            latest = {}
            for line in lines:
                latest.update(json.loads(line))
            for topic, (received, raw) in latest.items():
                if not 0 <= time.monotonic() - received <= MAX_AGE:
                    continue
                msg = deserialize_message(base64.b64decode(raw, validate=True), TOPICS[topic])
                if hasattr(msg, 'header') and not 0 <= (time.time_ns() - stamp_ns(msg)) / 1e9 <= MAX_AGE:
                    continue
                self.feedback.record(topic, msg, received)
                self.publishers[topic].publish(msg)
        rclpy.spin_once(self.node, timeout_sec=0.)
        live = self.feedback.fresh(JOINT_TOPIC) is not None
        if self.was_live and not live:
            print('真实关节反馈已过期。RViz 可能保留最后一帧；规划请求暂停。', flush=True)
        self.was_live = live

    def wait_ready(self, timeout=35):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.pump()
            if self.fk.service_is_ready() and self.plan.service_is_ready() and self.feedback.fresh(JOINT_TOPIC):
                return
        raise RuntimeError('等待真实关节反馈或 MoveIt 规划/FK 服务超时')

    def call(self, client, request):
        if not client.service_is_ready():
            raise RuntimeError('MoveIt 本地服务不可用')
        future = client.call_async(request)
        try:
            deadline = time.monotonic() + 12
            while not future.done() and time.monotonic() < deadline:
                self.pump()
            if not future.done():
                raise TimeoutError('MoveIt 本地服务超时')
            return future.result()
        finally:
            if not future.done():
                client.remove_pending_request(future)

    def compare_fk(self):
        joints, measured, skew = self.feedback.fk_pair()
        req = GetPositionFK.Request(fk_link_names=['link7'], robot_state=RobotState(joint_state=joints))
        req.header.frame_id = 'base_link'
        result = self.call(self.fk, req)
        if (result.error_code.val != 1 or len(result.pose_stamped) != 1
                or result.pose_stamped[0].header.frame_id != 'base_link'):
            raise RuntimeError(f'FK 返回无效，错误码 {result.error_code.val}')
        xyz, q = pose_values(result.pose_stamped[0].pose)
        actual, other = pose_values(measured.pose)
        dot = abs(sum(a*b for a, b in zip(q, other)))
        diff = math.dist(xyz, actual) * 1000
        angle = math.degrees(2 * math.acos(min(1., dot)))
        print('实际 SDK 法兰 XYZ', fmt(actual), 'XYZW', fmt(other))
        print('MoveIt link7 XYZ', fmt(xyz), 'XYZW', fmt(q))
        print(f'快照差 {diff:.2f} mm / {angle:.2f}°，采样时间差 {skew*1000:.1f} ms')

    def plan_once(self, args):
        if len(args) != 8 or args[0] not in {'joints', 'pose'}:
            raise ValueError('输入 p joints 或 p pose，再给出 7 个数值。参见 help')
        values = list(map(float, args[1:]))
        if not all(map(math.isfinite, values)):
            raise ValueError('输入必须是有限数值')
        goal = Constraints()
        if args[0] == 'joints':
            goal.joint_constraints = [
                JointConstraint(joint_name=name, position=value,
                                tolerance_above=.001, tolerance_below=.001, weight=1.)
                for name, value in zip(JOINTS, values)]
        else:
            norm = math.hypot(*values[3:])
            if abs(norm - 1.) > .02:
                raise ValueError('XYZW 四元数需为单位四元数')
            point = Pose()
            point.position.x, point.position.y, point.position.z = values[:3]
            point.orientation.w = 1.
            pc = PositionConstraint(link_name='tcp_link', weight=1.)
            pc.header.frame_id = 'base_link'
            pc.constraint_region.primitives = [SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.003])]
            pc.constraint_region.primitive_poses = [point]
            oc = OrientationConstraint(link_name='tcp_link', weight=1.)
            oc.header.frame_id = 'base_link'
            oc.orientation.x, oc.orientation.y, oc.orientation.z, oc.orientation.w = [
                value / norm for value in values[3:]]
            oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = .03
            goal.position_constraints, goal.orientation_constraints = [pc], [oc]
        start = self.feedback.joint_state()
        req = GetMotionPlan.Request()
        motion = req.motion_plan_request
        motion.group_name = 'arm'
        motion.pipeline_id = 'ompl'
        motion.start_state = RobotState(joint_state=start)
        motion.goal_constraints = [goal]
        motion.num_planning_attempts = 1
        motion.allowed_planning_time = 4.
        motion.max_velocity_scaling_factor = motion.max_acceleration_scaling_factor = .1
        result = self.call(self.plan, req).motion_plan_response
        if result.error_code.val != 1 or not result.trajectory.joint_trajectory.points:
            raise RuntimeError(f'规划失败或空轨迹，错误码 {result.error_code.val}')
        current = self.feedback.joint_state()
        before, after = joint_values(start), joint_values(current)
        if max(abs(before[j] - after[j]) for j in JOINTS) > .02:
            raise RuntimeError('规划期间关节位置变化超过 0.02 rad，已丢弃预览')
        self.preview.publish(DisplayTrajectory(model_id='agx_arm', trajectory_start=result.trajectory_start,
                                               trajectory=[result.trajectory]))
        print(f'规划完成，{len(result.trajectory.joint_trajectory.points)} 点，{result.planning_time:.2f} s。'
              '已发送 RViz 预览；现场障碍物尚未建模。')

    def run(self):
        print(HELP)
        data = b''
        print('NERO REAL [仅规划]> ', end='', flush=True)
        while rclpy.ok():
            self.pump()
            if select.select([sys.stdin], [], [], 0.)[0]:
                chunk = os.read(sys.stdin.fileno(), 4096)
                if not chunk:
                    return
                data += chunk
            while b'\n' in data:
                line, data = data.split(b'\n', 1)
                args = line.decode(errors='replace').lower().split()
                if args == ['q']:
                    return
                try:
                    if args == ['i']:
                        self.feedback.display()
                    elif args == ['f']:
                        self.compare_fk()
                    elif args[:1] == ['p']:
                        self.plan_once(args[1:])
                    elif args == ['help']:
                        print(HELP)
                    elif args:
                        print('未知命令，输入 help')
                except (RuntimeError, ValueError, TimeoutError) as exc:
                    print(exc)
                print('NERO REAL [仅规划]> ', end='', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not os.environ.get('DISPLAY'):
        parser.error('请在 NoMachine 当前图形桌面终端运行，需要 DISPLAY')
    RUN.mkdir(parents=True, exist_ok=True)
    processes = ViewProcesses()
    node = None
    result = 0
    with (RUN / 'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('NERO REAL 已启动', file=sys.stderr)
            return 1
        for sig in SIGNALS:
            signal.signal(sig, processes.interrupt)
        try:
            ensure_domain_available()
            env = environment()
            os.environ.clear()
            os.environ.update(env)
            # Bound files produced by this process tree and keep core dumps off.
            for limit, ceiling in ((resource.RLIMIT_FSIZE, 8 * 1024 * 1024), (resource.RLIMIT_CORE, 0)):
                soft, hard = resource.getrlimit(limit)
                resource.setrlimit(limit, (ceiling if soft < 0 else min(soft, ceiling), hard))
            rclpy.init(args=[], domain_id=DOMAIN, signal_handler_options=SignalHandlerOptions.NO)
            node = Node('console', namespace=NS, start_parameter_services=False)
            until = time.monotonic() + 1.5
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=.1)
                if any((name, ns) != ('console', NS) for name, ns in node.get_node_names_and_namespaces()):
                    raise RuntimeError(f'Domain {DOMAIN} 发现已有节点')
            source = dict(env, ROS_DOMAIN_ID='0', ROS_AUTOMATIC_DISCOVERY_RANGE='SUBNET')
            reader = processes.start('bridge', [sys.executable, str(ROOT / 'nero_real_bridge.py')],
                                     env=source, pipe=True)
            console = Console(node, processes, reader.stdout)
            until = time.monotonic() + 18
            while not console.feedback.fresh(JOINT_TOPIC):
                console.pump()
                if time.monotonic() >= until:
                    raise RuntimeError(f'Domain 0 反馈或身份核验超时，查看 {RUN / "bridge.log"}')
            # RViz/Qt may consult HOME for application settings. Preserve the
            # desktop's X11 credentials while keeping view settings project-local.
            view_home = RUN / 'view-home'
            view_home.mkdir(exist_ok=True)
            view_env = dict(env, HOME=str(view_home))
            if not view_env.get('XAUTHORITY'):
                view_env['XAUTHORITY'] = str(Path.home() / '.Xauthority')
            processes.start('view', ['ros2', 'launch', str(ROOT / 'nero_real_view.launch.py')],
                            env=view_env)
            console.wait_ready()
            print(f'Domain {DOMAIN} 本机观察就绪。只规划，现场障碍物尚未建模。')
            console.run()
        except KeyboardInterrupt:
            pass
        except Exception as exc:
            print(f'NERO REAL 退出 · {exc}', file=sys.stderr)
            result = 1
        finally:
            for sig in SIGNALS:
                signal.signal(sig, signal.SIG_IGN)
            if not processes.close(list(processes.owned)):
                result = 1
            for process in processes.stack.values():
                if process.stdout is not None:
                    process.stdout.close()
            if node is not None:
                node.destroy_node()
            rclpy.try_shutdown()
    return result


if __name__ == '__main__':
    sys.exit(main())
