"""Compare one MoveIt trajectory on the normal simulation controller and SDK JS in memory."""
from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.signals import SignalHandlerOptions

from benchmark_motion import MUJOCO_PY, motion_plan, require
from nero_client import NeroClient
import nero_platform as stack
from pick_place import PickPlace
from planning_scene_node import run as sync_scene

ROOT = Path(__file__).resolve().parent
RUN = ROOT / '.runtime' / 'move_js'
RATES = [20, 50, 100, 200]
JOINTS = [f'joint{i}' for i in range(1, 8)]


def wait_active(robot):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = robot.status(timeout=1.)
        if state['state'] == 'EXECUTING' and state['current_target']['op'] == 'follow_trajectory':
            return
        time.sleep(.01)
    raise RuntimeError('No active trajectory for cancellation')


def future_result(node, future, timeout=10.):
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done() or future.result() is None:
        raise RuntimeError('Action response timed out')
    return future.result()


def cancel_trial(node, robot, trajectory, args, hz):
    if hz is not None:
        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(robot._request, 'follow_trajectory', dict(args, js_hz=hz), 15)
            wait_active(robot)
            time.sleep(.30)
            started = time.monotonic()
            require(robot.stop())
            result = job.result(timeout=5)
        if result['success'] or result['reason'] != 'stopped':
            raise RuntimeError(f'Expected SDK stream to stop, got {result}')
    else:
        action = ActionClient(node, FollowJointTrajectory,
                              '/nero_sim_arm_controller/follow_joint_trajectory')
        try:
            if not action.wait_for_server(timeout_sec=3):
                raise RuntimeError('Simulation controller unavailable')
            handle = future_result(node, action.send_goal_async(
                FollowJointTrajectory.Goal(trajectory=trajectory.joint_trajectory)))
            if not handle.accepted:
                raise RuntimeError('Controller goal refused')
            result = handle.get_result_async()
            wait_active(robot)
            time.sleep(.30)
            started = time.monotonic()
            reply = future_result(node, handle.cancel_goal_async())
            if not reply.goals_canceling or future_result(node, result).status != GoalStatus.STATUS_CANCELED:
                raise RuntimeError('Expected controller cancellation')
        finally:
            action.destroy()
    return started


def execute(node, robot, trajectory, args, hz, cancel=False):
    require(robot.reset_scene())
    node.pp_state(robot)
    path = RUN / 'trace.json'
    path.unlink(missing_ok=True)
    started = time.monotonic()
    result = {'rate_hz': hz, 'cancel': cancel, 'success': False}
    try:
        if cancel:
            result['cancel_request'] = cancel_trial(node, robot, trajectory, args, hz)
        elif hz is None:
            node.pp_execute(trajectory, robot)
        else:
            reply = require(robot._request('follow_trajectory', dict(args, js_hz=hz), 15))
            result['expected_targets'] = reply['expected_targets']
        result['success'] = True
    except (TimeoutError, RuntimeError) as error:
        result['failure'] = str(error)
    result['outer_wall_s'] = time.monotonic() - started
    if path.exists():
        result['trace'] = json.loads(path.read_text())
    return result


def setup(processes, node):
    processes.start('simulation', [MUJOCO_PY, 'move_js_sim.py'], stack=True)
    for name, script in (('joint_bridge', 'mujoco_joint_bridge.py'),
                         ('trajectory', 'trajectory_action_server.py')):
        processes.start(name, [sys.executable, script], stack=True)
    processes.start('moveit', ['ros2', 'launch', str(ROOT / 'benchmark_sim.launch.py'),
                               'arm_type:=nero', 'effector_type:=agx_gripper',
                               'tcp_offset:=[0.157, 0., -0.0235, 0., 0., 0.]'], stack=True)
    end = time.monotonic() + 35.
    while time.monotonic() < end:
        processes.check()
        rclpy.spin_once(node, timeout_sec=.05)
        names = node.get_node_names()
        if (any('agx_arm_ctrl' in name for name in names)
                or any(name.startswith('/control/') for name, _ in node.get_topic_names_and_types())):
            raise RuntimeError('Unexpected real control endpoint in isolated graph')
        if node.motion_client.service_is_ready() and node.execute_client.server_is_ready():
            return
    raise RuntimeError('MoveIt execution services did not become ready')


def main():
    (ROOT / '.runtime' / 'platform').mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    stack.LOGS = RUN
    processes, node = stack.Processes(), None
    with (ROOT / '.runtime' / 'platform' / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stack.reject_existing()
        os.environ.update(NERO_MOVE_JS_OUTPUT=str(RUN), TMPDIR=str(RUN),
                          PYTHONDONTWRITEBYTECODE='1')
        os.environ.pop('FASTDDS_ENVIRONMENT_FILE', None)
        os.environ.pop('ROS_DISCOVERY_SERVER', None)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, processes.interrupt)
        try:
            stack.isolation(processes)
            rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
            node = PickPlace('red')
            setup(processes, node)
            with NeroClient() as robot:
                node.pp_state(robot)
                sync_scene(node)
                state, _, status = node.pp_state(robot)
                goal = np.array(status['joints_rad']) + [-.12, .08, .07, -.08, .03, .07, .05]
                trajectory = motion_plan(node, state, 'joint', goal, None)
                jt = trajectory.joint_trajectory
                args = {'joint_names': list(jt.joint_names), 'points': [
                    {'time_s': p.time_from_start.sec + p.time_from_start.nanosec * 1e-9,
                     'positions': list(p.positions), 'velocities': list(p.velocities),
                     'accelerations': list(p.accelerations), 'effort': list(p.effort)}
                    for p in jt.points]}
                results = []
                for hz, cancel in [(rate, mode) for mode in (False, True) for rate in [None, *RATES]]:
                    result = execute(node, robot, trajectory, args, hz, cancel)
                    results.append(result)
                    print({k: v for k, v in result.items() if k != 'trace'}, flush=True)
                    (RUN / 'results.json').write_text(json.dumps({'trajectory': args, 'runs': results}))
        finally:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, signal.SIG_IGN)
            processes.close(list(processes.owned))
            if node is not None:
                node.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
