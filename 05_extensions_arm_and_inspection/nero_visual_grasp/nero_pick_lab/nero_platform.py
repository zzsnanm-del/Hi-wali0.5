#!/usr/bin/env python3
"""Supervise the isolated NERO simulation and run its interactive console."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
from threading import Event, Lock, Thread, current_thread, main_thread
import time

import rclpy
from control_msgs.action import FollowJointTrajectory, GripperCommand
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import (ApplyPlanningScene, GetCartesianPath, GetMotionPlan,
                             GetPlanningScene, GetPositionFK, GetStateValidity)
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

from nero_client import NeroClient
import planning_scene_node

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / '.runtime' / 'platform'
PYTHON = '/usr/bin/python3'
COLORS = {'1': 'red', '2': 'green', '3': 'blue'}
NODES = {'nero_grasp_lab', 'nero_mujoco_joint_bridge', 'nero_color_vision', 'nero_grasp_pose',
         'nero_trajectory_action_server', 'nero_gripper_action_server', 'move_group',
         'robot_state_publisher', 'nero_world_to_base', 'rviz'}
LIVE_TOPICS = {'/nero_lab/moveit_joint_states': JointState, '/nero_lab/camera/rgb': Image,
               '/nero_lab/vision/detections': String}
SERVICES = {'/get_planning_scene': GetPlanningScene, '/apply_planning_scene': ApplyPlanningScene,
            '/plan_kinematic_path': GetMotionPlan, '/compute_cartesian_path': GetCartesianPath,
            '/compute_fk': GetPositionFK, '/check_state_validity': GetStateValidity}
HELP = '''1 / 2 / 3   分拣红 / 绿 / 蓝方块
  a         依次分拣未完成方块，失败即停
  h         通过 MoveIt 回 Home，保留场景
  r         复位仿真场景并同步 MoveIt（会清空持物及分拣状态）
  m         修改方块位置，或输入 m red 0.42 -0.10（世界 XY，单位 m，Z 为台面）
  s         停止当前运动并保持夹爪，停止后用 r 恢复
  i         查看实时状态与最近任务
  q         退出并关闭本次启动的进程
  help      显示帮助'''


class Processes:
    def __init__(self):
        self.owned = []
        self.stack = {}
        self.starting = False
        self.interrupted = False
        self.cleanup_lock = Lock()

    def interrupt(self, _signum, _frame):
        if self.interrupted:
            return
        self.interrupted = True
        if not self.starting:
            raise KeyboardInterrupt

    def start(self, name, argv, *, stack=False, env=None):
        # Defer a signal during Popen until the new process group is tracked.
        in_main = current_thread() is main_thread()
        if in_main:
            self.starting = True
        try:
            if self.interrupted:
                if in_main:
                    raise KeyboardInterrupt
                raise RuntimeError('平台正在退出')
            path = LOGS / f'{name}.log'
            with path.open('w') as log:
                process = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                self.owned.append(process)
            if stack:
                self.stack[name] = process
        finally:
            if in_main:
                self.starting = False
        if in_main and self.interrupted:
            raise KeyboardInterrupt
        return process, path

    def check(self):
        for name, process in self.stack.items():
            if process.poll() is not None:
                raise RuntimeError(f'{name} 已退出（{process.returncode}），日志 {LOGS / (name + ".log")}')

    @staticmethod
    def signal(process, sig):
        try:
            os.killpg(process.pid, sig)
            return True
        except ProcessLookupError:
            return False

    def close(self, processes):
        with self.cleanup_lock:
            processes = [p for p in processes if p in self.owned]
            remaining = list(reversed(processes))
            for sig, seconds in ((signal.SIGINT, 3), (signal.SIGTERM, 2), (signal.SIGKILL, 1)):
                deadline = time.monotonic() + seconds
                remaining = [p for p in remaining if self.signal(p, sig)]
                while remaining and time.monotonic() < deadline:
                    for p in remaining:
                        p.poll()
                    remaining = [p for p in remaining if self.signal(p, 0)]
                    if remaining:
                        time.sleep(.05)
            for p in processes:
                p.poll()
                if p not in remaining and p in self.owned:
                    self.owned.remove(p)
            if remaining:
                print('以下进程组仍存在，请检查', [p.pid for p in remaining], file=sys.stderr)
            return not remaining


def reject_existing():
    markers = {'run_ros_viewer.py', 'vision_node.py', 'grasp_pose_node.py', 'mujoco_joint_bridge.py',
               'trajectory_action_server.py', 'gripper_action_server.py', 'mujoco_moveit_execute.launch.py',
               'pick_place.py', 'nero_platform_home.py'}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            cwd = (proc / 'cwd').resolve(strict=True)
        except OSError:
            continue
        if any(Path(arg).name in markers and (cwd / arg).resolve() == ROOT / Path(arg).name
               for arg in args):
            raise RuntimeError(f'已有本项目进程 PID {proc.name}，请先在原会话关闭')


def configure_display():
    """Check the X11 display before launching either graphical application."""
    requested = os.environ.get('DISPLAY')
    authority = os.environ.get('XAUTHORITY')
    runtime = Path(f'/run/user/{os.getuid()}')
    authorities = [authority]
    gdm_authority = runtime / 'gdm' / 'Xauthority'
    if not authority and gdm_authority.is_file():
        authorities.append(str(gdm_authority))

    if requested:
        displays = [requested]
    else:
        displays = [f':{path.name[1:]}' for path in sorted(Path('/tmp/.X11-unix').glob('X*'))
                    if path.name[1:].isdigit() and path.is_socket() and path.stat().st_uid == os.getuid()]

    usable = {}
    for display in displays:
        for auth in authorities:
            env = dict(os.environ, DISPLAY=display)
            if auth:
                env['XAUTHORITY'] = auth
            try:
                check = subprocess.run(['xrandr', '--listmonitors'], env=env, text=True,
                                       capture_output=True, timeout=2)
            except FileNotFoundError as exc:
                raise RuntimeError('找不到 xrandr，无法检查 MuJoCo 和 RViz 的 X11 显示') from exc
            except subprocess.TimeoutExpired:
                continue
            header, _, monitors = check.stdout.partition('\n')
            if check.returncode == 0 and header.startswith('Monitors: ') and header != 'Monitors: 0':
                usable[display] = (auth, ', '.join(line.split()[-1]
                                                  for line in monitors.splitlines() if line.split()))
                break

    if len(usable) > 1:
        choices = '、'.join(f'{display} ({monitors})' for display, (_, monitors) in usable.items())
        raise RuntimeError(f'当前终端没有 DISPLAY，可用图形桌面有 {choices}。'
                           f'请在目标桌面的终端运行，或指定 DISPLAY={next(iter(usable))} ./nero_lab.sh')
    if not usable:
        detail = f'DISPLAY={requested} 无法连接或没有活动显示器' if requested else '未找到可用的本机图形桌面'
        raise RuntimeError(f'{detail}。请在 NoMachine 或服务器桌面的终端运行，'
                           '或检查 DISPLAY 和 XAUTHORITY')
    display, (auth, monitors) = next(iter(usable.items()))
    os.environ['DISPLAY'] = display
    if auth:
        os.environ['XAUTHORITY'] = auth
    print(f'图形窗口显示在 {display} ({monitors})', flush=True)


def isolation(processes):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    for key in ('ROS_LOCALHOST_ONLY', 'ROS_STATIC_PEERS', 'ROS_DISCOVERY_SERVER',
                'ROS_SUPER_CLIENT', 'FASTDDS_DEFAULT_PROFILES_FILE', 'FASTDDS_BUILTIN_TRANSPORTS'):
        os.environ.pop(key, None)
    os.environ.update(ROS_DOMAIN_ID='108', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                      RMW_IMPLEMENTATION='rmw_fastrtps_cpp', PYTHONUNBUFFERED='1',
                      FASTRTPS_DEFAULT_PROFILES_FILE=str(ROOT / 'fastdds_platform.xml'),
                      ROS_LOG_DIR=str(LOGS / 'ros'), NERO_MOVEIT_ONLY='1')
    processes.start('discovery', ['fast-discovery-server', '-i', '0', '-l', '127.0.0.1',
                                  '-p', str(port)], stack=True)
    os.environ['ROS_DISCOVERY_SERVER'] = f'127.0.0.1:{port}'
    # See every endpoint in this private discovery graph, including duplicate nodes.
    os.environ['ROS_SUPER_CLIENT'] = 'TRUE'


class Platform:
    def __init__(self, processes, robot, node):
        self.processes, self.robot, self.node = processes, robot, node
        self.services = {name: node.create_client(kind, name) for name, kind in SERVICES.items()}
        self.actions = {name: ActionClient(node, kind, name) for kind, name in (
            (FollowJointTrajectory, '/nero_sim_arm_controller/follow_joint_trajectory'),
            (GripperCommand, '/nero_sim_gripper_controller/gripper_cmd'),
            (ExecuteTrajectory, '/execute_trajectory'),
        )}
        self.live = {}
        for name, kind in LIVE_TOPICS.items():
            node.create_subscription(kind, name, lambda msg, topic=name: self.record(topic, msg),
                                     qos_profile_sensor_data)
        self.worker = self.child = self.last = None
        self.cancel = Event()
        self.lock = Lock()
        self.dirty = False
        self.operation = None

    def record(self, topic, msg):
        if isinstance(msg, JointState) and not {f'joint{i}' for i in range(1, 8)} <= set(msg.name):
            return
        try:
            if isinstance(msg, String):
                sec, nanosec = json.loads(msg.data)['stamp']
            else:
                stamp = msg.header.stamp
                sec, nanosec = stamp.sec, stamp.nanosec
        except (ValueError, KeyError, TypeError):
            return
        if 0 <= time.time_ns() - (sec * 1_000_000_000 + nanosec) < 2_000_000_000:
            self.live[topic] = time.monotonic()

    def ready(self, timeout):
        end = time.monotonic() + timeout
        while True:
            self.processes.check()
            if self.cancel.is_set():
                raise RuntimeError('任务已停止')
            rclpy.spin_once(self.node, timeout_sec=.1)
            nodes = self.node.get_node_names()
            # MoveIt and RViz create internal nodes sharing their process node name.
            duplicates = sorted(name for name in NODES - {'move_group', 'rviz'}
                                if nodes.count(name) > 1)
            if duplicates:
                raise RuntimeError(f'发现重复节点 {duplicates}')
            missing = sorted(NODES - set(nodes))
            missing += [name for name, client in self.services.items() if not client.service_is_ready()]
            missing += [name for name, action in self.actions.items() if not action.server_is_ready()]
            missing += [topic for topic in LIVE_TOPICS
                        if time.monotonic() - self.live.get(topic, -1e9) > 2.]
            if not missing:
                status = self.robot.status(timeout=2.)
                if status['state'] in {'IDLE', 'STOPPED', 'ERROR'} and not status['current_target']:
                    return status
                missing = ['MuJoCo 尚未空闲']
            if time.monotonic() >= end:
                raise RuntimeError(f'系统未就绪，缺少 {", ".join(missing)}')

    def scene(self):
        request = GetPlanningScene.Request()
        request.components.components = (PlanningSceneComponents.ALLOWED_COLLISION_MATRIX |
                                         PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
        return planning_scene_node.call(self.node, self.services['/get_planning_scene'], request).scene

    def clean_scene_required(self):
        scene = self.scene()
        if scene.robot_state.attached_collision_objects or scene.allowed_collision_matrix != self.acm:
            self.dirty = True
            raise RuntimeError('MoveIt 有残留附件或临时碰撞权限，请用 r 复位')

    def start(self):
        print('正在启动 MuJoCo、视觉、MoveIt 和 RViz…', flush=True)
        self.processes.start('mujoco', [str(Path.home() / 'robot_ws/nero/.venv/bin/python'),
                                        'run_ros_viewer.py'], stack=True)
        for name, entry, args in (
            ('bridge', 'mujoco_joint_bridge.py', []), ('trajectory', 'trajectory_action_server.py', []),
            ('gripper', 'gripper_action_server.py', []), ('vision', 'vision_node.py', ['--color', 'all']),
            ('grasp_pose', 'grasp_pose_node.py', []),
        ):
            self.processes.start(name, [PYTHON, entry, *args], stack=True)
        self.processes.start('moveit', ['ros2', 'launch', str(ROOT / 'mujoco_moveit_execute.launch.py'),
                                       'arm_type:=nero', 'effector_type:=agx_gripper',
                                       'tcp_offset:=[0.157, 0.0, -0.0235, 0.0, 0.0, 0.0]'], stack=True)
        self.ready(45)
        self.acm = self.scene().allowed_collision_matrix
        self.clean_scene_required()
        planning_scene_node.run(self.node, baseline_acm=self.acm)
        print('\nNERO 仿真控制台已就绪\n' + HELP, flush=True)

    def task_process(self, name, *argv):
        with self.lock:
            if self.cancel.is_set():
                raise RuntimeError('任务已停止')
            process, log = self.processes.start(name, [PYTHON, *argv])
            self.child = process
        try:
            deadline = time.monotonic() + 600
            while process.poll() is None:
                self.processes.check()
                if self.cancel.wait(.1) or time.monotonic() >= deadline:
                    raise RuntimeError('任务已停止' if self.cancel.is_set() else '任务超时')
            if self.cancel.is_set():
                raise RuntimeError('任务已停止')
            if process.returncode:
                lines = log.read_text(errors='replace').strip().splitlines()
                raise RuntimeError(f'{name} 失败，{lines[-1] if lines else process.returncode}。日志 {log}')
        finally:
            self.processes.close([process])
            with self.lock:
                self.child = None

    @staticmethod
    def require(result):
        if not result['success']:
            raise RuntimeError(f"{result['reason']}，{result['detail']}")

    def execute(self, command, args):
        status = self.ready(5)
        if command == 'r':
            self.dirty = True
            self.require(self.robot.reset_scene())
            # The joint bridge must publish the post-reset state before synchronization.
            time.sleep(.3)
            planning_scene_node.run(self.node, baseline_acm=self.acm)
            self.dirty = False
            return
        if self.dirty or status['state'] != 'IDLE' or status['held_color']:
            raise RuntimeError('当前场景需恢复，请检查状态后用 r 复位')
        self.clean_scene_required()
        if command == 'm':
            self.dirty = True
            moved = self.robot.move_cube(*args)
            if moved['reason'] in {'invalid_position', 'occupied_position', 'unknown_color', 'gripper_loaded'}:
                self.dirty = False  # Rejected before touching the physical scene.
            self.require(moved)
            planning_scene_node.run(self.node, baseline_acm=self.acm)
            self.dirty = False
        elif command == 'h':
            self.task_process('home', 'nero_platform_home.py')
        else:
            colors = list(COLORS.values()) if command == 'a' else [COLORS[command]]
            for color in colors:
                if self.robot.status()['objects'][color]['sorted']:
                    print(f'{color} 已分拣，跳过', flush=True)
                    continue
                self.dirty = True
                print(f'{color} → Home 观察位 → 视觉抓放', flush=True)
                self.task_process('home', 'nero_platform_home.py')
                self.task_process(f'pick_{color}', 'pick_place.py', '--color', color, '--execute')
                if not self.robot.status()['objects'][color]['sorted']:
                    raise RuntimeError(f'{color} 抓放结束但 MuJoCo 未确认分拣')
                self.clean_scene_required()
                self.dirty = False
                print(f'{color} 分拣完成', flush=True)

    def run_task(self, command, args):
        start = time.monotonic()
        result = '完成'
        try:
            self.execute(command, args)
        except Exception as exc:
            result = f'失败 · {exc}'
            if self.dirty or command == 'h':
                self.hold()
        finally:
            self.last = f'{command} · {time.monotonic() - start:.2f} s · {result}'
            print(f'\n{self.last}\nNERO> ', end='', flush=True)

    def hold(self):
        try:
            self.require(self.robot.stop(timeout=2.))
            print('已请求 MuJoCo 保持当前姿态和夹爪指令', flush=True)
        except Exception as exc:
            print(f'未确认停止请求 · {exc}', flush=True)

    def stop(self):
        with self.lock:
            self.cancel.set()
            if self.child is not None:
                self.processes.signal(self.child, signal.SIGINT)
        self.hold()

    def status(self):
        state = self.robot.status(timeout=2.)
        tcp = state['tcp_pose']
        print(f"MuJoCo {state['state']} | 平台任务 {self.operation if self.busy else '空闲'} | "
              f"场景版本 {state['scene_revision']} | 待恢复 {self.dirty or state['state'] != 'IDLE'}")
        print(f"TCP {tcp['frame_id']} XYZ {fmt(tcp['xyz_m'])} m · XYZW {fmt(tcp['quaternion_xyzw'])}")
        print(f"关节 {fmt(state['joints_rad'])} rad")
        print(f"夹爪关节 {fmt(state['gripper_joint_positions_m'])} m · 持有 {state['held_color'] or '无'}")
        for color, obj in state['objects'].items():
            print(f"{color:5} {fmt(obj['xyz_m'])} m · {'已分拣' if obj['sorted'] else '未分拣'}")
        if self.last:
            print(f'最近任务 {self.last}')
        if (last := state['last_result']) and not last['success']:
            print(f"控制器错误 {last['reason']} · {last['detail']}")

    @property
    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def console(self):
        data = b''
        editing = False
        print('NERO> ', end='', flush=True)
        while True:
            self.processes.check()
            if b'\n' not in data:
                if not select.select([sys.stdin], [], [], .25)[0]:
                    continue
                chunk = os.read(sys.stdin.fileno(), 4096)
                if not chunk:
                    return
                data += chunk
                continue
            raw, data = data.split(b'\n', 1)
            tokens = raw.decode(errors='replace').lower().split()
            if not tokens:
                editing = False
                print('NERO> ', end='', flush=True)
                continue
            command, *args = tokens
            if editing and command not in {'q', 's', 'i', 'help'}:
                command, args = 'm', tokens
            editing = False
            try:
                if command == 'q':
                    return
                if command == 'help':
                    print(HELP)
                elif command == 'i':
                    self.status()
                elif command == 's':
                    if self.busy and self.operation in {'r', 'm'}:
                        print('场景编辑正在同步，当前没有运动轨迹')
                    else:
                        self.stop()
                elif command in {*COLORS, 'a', 'h', 'r', 'm'}:
                    if self.busy:
                        raise RuntimeError('正在执行任务，可输入 i 查看或 s 停止运动')
                    if command == 'm' and not args:
                        editing = True
                        print('方块 red/green/blue 及世界坐标 X Y> ', end='', flush=True)
                        continue
                    if command == 'm':
                        if len(args) != 3 or args[0] not in COLORS.values():
                            raise ValueError('格式为 m red X Y')
                        args = [args[0], float(args[1]), float(args[2])]
                        if not all(map(math.isfinite, args[1:])):
                            raise ValueError('坐标必须为有限数值')
                    elif args:
                        raise ValueError('此指令不需要参数')
                    self.cancel.clear()
                    self.operation = command
                    self.worker = Thread(target=self.run_task, args=(command, args), daemon=True)
                    self.worker.start()
                    continue
                else:
                    print('未知指令，输入 help 查看命令')
            except Exception as exc:
                print(exc)
            print('NERO> ', end='', flush=True)


def fmt(values):
    return '[' + ', '.join(f'{value:.4f}' for value in values) + ']'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sim-only', action='store_true', help='确认实体机械臂已断开')
    args = parser.parse_args()
    if not args.sim_only:
        if not sys.stdin.isatty() or input('确认实体机械臂已断电或断开控制链路 [输入 yes] ').strip() != 'yes':
            parser.error('仅供仿真。断开实体机械臂后确认，或使用 --sim-only 显式确认')
    LOGS.mkdir(parents=True, exist_ok=True)
    processes = Processes()
    with (LOGS / 'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('NERO 交互平台已启动', file=sys.stderr)
            return 1
        platform = None
        node = None
        robot = None

        signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        failed = False
        try:
            for sig in signals:
                signal.signal(sig, processes.interrupt)
            reject_existing()
            configure_display()
            isolation(processes)
            from rclpy.signals import SignalHandlerOptions
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node('nero_platform')
            robot = NeroClient()
            platform = Platform(processes, robot, node)
            platform.start()
            platform.console()
        except KeyboardInterrupt:
            pass
        except Exception as exc:
            print(f'平台退出 · {exc}', file=sys.stderr, flush=True)
            failed = True
        finally:
            for sig in signals:
                signal.signal(sig, signal.SIG_IGN)
            try:
                if platform and platform.busy:
                    if platform.operation not in {'r', 'm'}:
                        platform.stop()
                    platform.worker.join(3.)
            finally:
                owned = list(processes.owned)
                if owned:
                    print('正在关闭本次启动的 NERO 进程…', flush=True)
                    if processes.close(owned):
                        print('NERO 进程已全部关闭', flush=True)
                    else:
                        failed = True
            if platform and platform.busy:
                platform.worker.join(2.)
            if not platform or not platform.busy:
                if robot:
                    robot.close()
                if node:
                    node.destroy_node()
                rclpy.try_shutdown()
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
