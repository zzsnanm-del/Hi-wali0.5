"""Run the NERO benchmark on a fresh private Domain 108 simulation only."""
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
from rclpy.signals import SignalHandlerOptions
from moveit_msgs.msg import Constraints, JointConstraint, OrientationConstraint, PositionConstraint
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan
from shape_msgs.msg import SolidPrimitive

from moveit_plan_node import make_pose
from nero_client import NeroClient
import nero_platform as stack
from pick_place import PickPlace
from planning_scene_node import run as sync_scene

ROOT = Path(__file__).resolve().parent
RUN = ROOT / '.runtime' / 'bench'
MUJOCO_PY = str(Path.home() / 'robot_ws' / 'nero' / '.venv' / 'bin' / 'python')
FREE_GOAL = [-.28, .05, .21, 1.54, .04, .08, 1.36]
OBSTACLE_GOAL = [.397650294, .447191865, .367607176, 1.304635693, -.014233946, .745144324, 1.091151497]
JOINTS = [f'joint{i}' for i in range(1, 8)]


def require(result):
    if not result['success']:
        raise RuntimeError(f"{result['reason']}: {result['detail']}")
    return result


def trace():
    path = RUN / 'physics.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def metrics(rows, start, end, line):
    if not rows:
        return {}
    points = np.asarray(rows[0]['xyz'])
    data = dict(physics_s=sum(r['physics_s'] for r in rows),
                obstacle_contact_episodes=sum(r['obstacle_contact_episodes'] for r in rows),
                path_mm=1000 * sum(r['path_m'] for r in rows),
                red_held=any(r['red_held'] for r in rows),
                red_lift_mm=1000 * max(r['red_lift_m'] for r in rows),
                red_sorted=rows[-1]['red_sorted'])
    for key in ('peak_speed', 'peak_accel', 'rms_jerk', 'max_step_rad'):
        data[key] = max(r[key] for r in rows)
    if rows[0]['clearance_m'] is not None:
        data['clearance_mm'] = 1000 * min(r['clearance_m'] for r in rows)
    if points.size:
        data['endpoint_mm'] = 1000 * float(np.linalg.norm(points[-1] - end))
    if points.size and line is not None:
        direction, rotation = line
        offsets = points - start
        projections = (offsets @ direction)[:, None] * direction
        data['max_line_error_mm'] = 1000 * float(np.linalg.norm(offsets - projections, axis=1).max())
        # The fixed target orientation is the initial TCP orientation.
        rotations = np.asarray(rows[0]['rotation'])
        cosines = (np.einsum('ijk,jk->i', rotations, rotation) - 1) * .5
        data['max_orientation_deg'] = float(np.degrees(np.arccos(np.clip(cosines, -1, 1))).max())
    return data


def world_pose(pose):
    p = pose.position
    return np.array([-p.x, -p.y, p.z])


def base_pose(xyz, q_world):
    # base<-world is the existing simulation's half-turn about Z.
    x, y, z, w = q_world
    return make_pose(np.asarray(xyz) * [-1, -1, 1], np.array([-y, x, w, -z]))


def world_rotation(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def motion_plan(node, state, mode, goal, pose):
    if mode == 'linear':
        req = GetCartesianPath.Request()
        req.header.frame_id = 'base_link'
        req.start_state, req.group_name, req.link_name = state, 'arm', 'tcp_link'
        req.waypoints = [pose]
        req.max_step, req.jump_threshold, req.avoid_collisions = .002, 2., True
        req.max_velocity_scaling_factor = req.max_acceleration_scaling_factor = .1
        if hasattr(req, 'revolute_jump_threshold'):
            req.revolute_jump_threshold = .10
        response = node.call(node.cartesian_client, req)
        if response.error_code.val != 1 or response.fraction < .999999:
            raise RuntimeError(f'Cartesian fraction={response.fraction}, code={response.error_code.val}')
        return response.solution
    constraint = Constraints()
    if mode == 'joint':
        constraint.joint_constraints = [
            JointConstraint(joint_name=name, position=q, tolerance_above=.001,
                            tolerance_below=.001, weight=1.)
            for name, q in zip(JOINTS, goal)
        ]
    else:
        pc = PositionConstraint(link_name='tcp_link', weight=1.)
        pc.header.frame_id = 'base_link'
        pc.constraint_region.primitives = [SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.001])]
        pc.constraint_region.primitive_poses = [pose]
        oc = OrientationConstraint(link_name='tcp_link', orientation=pose.orientation, weight=1.)
        oc.header.frame_id = 'base_link'
        oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = .01
        constraint.position_constraints, constraint.orientation_constraints = [pc], [oc]
    req = GetMotionPlan.Request()
    motion = req.motion_plan_request
    motion.group_name, motion.start_state = 'arm', state
    motion.allowed_planning_time, motion.num_planning_attempts = 8., 5
    motion.max_velocity_scaling_factor = motion.max_acceleration_scaling_factor = .1
    motion.goal_constraints = [constraint]
    response = node.call(node.motion_client, req).motion_plan_response
    if response.error_code.val != 1:
        raise RuntimeError(f'MoveIt planning code={response.error_code.val}')
    return response.trajectory


def motion_test(node, robot, backend, name, mode, fixture):
    require(robot._request('reset_scene', {'fixture': fixture}, 10))
    state, _, status = node.pp_state(robot)
    start = np.array(status['tcp_pose']['xyz_m'])
    goal = OBSTACLE_GOAL if fixture == 'obstacle' else FREE_GOAL
    changed = copy.deepcopy(state)
    changed.joint_state.position = [
        goal[JOINTS.index(name)] if name in JOINTS else q
        for name, q in zip(state.joint_state.name, state.joint_state.position)]
    target = node.fk_pose(changed)
    end = world_pose(target)
    orient = target.orientation
    world_q = [orient.y, -orient.x, -orient.w, orient.z]
    line = None
    if mode == 'linear':
        # Fixed absolute target for either backend. Both runs start at the settled Home.
        end = start + [.045, -.04, .01]
        world_q = status['tcp_pose']['quaternion_xyzw']
        direction = (end - start) / np.linalg.norm(end - start)
        line = (direction, world_rotation(world_q))
        target = base_pose(end, world_q)
    begin = len(trace())
    wall_start = time.monotonic()
    output = dict(test=name, backend=backend, goal_xyz=end.tolist(), start_xyz=start.tolist())
    try:
        if backend == 'sdk_sim':
            if mode == 'joint':
                require(robot.move_joints(goal))
            else:
                require(robot._request('move_pose', {'xyz': end.tolist(), 'quaternion_xyzw': world_q,
                                                     'linear': mode == 'linear'}, 30))
            output['plan_ok'] = True
        else:
            trajectory = motion_plan(node, state, mode, goal, target)
            output['plan_ok'] = True
            node.pp_execute(trajectory, robot)
        output['success'] = True
    except (RuntimeError, TimeoutError) as error:
        output.update(success=False, failure=str(error))
        output.setdefault('plan_ok', False)
    rows = trace()[begin:]
    output.update(metrics(rows, start, end, line))
    output['wall_s'] = time.monotonic() - wall_start
    if rows and rows[-1]['physics_s'] == 0.:
        output.pop('endpoint_mm', None)
    if mode == 'joint' and output['success']:
        output['endpoint_joint_rad'] = max(abs(x-y) for x, y in zip(goal, robot.status()['joints_rad']))
    if output['success']:
        desired = world_rotation(world_q)
        actual_rotation = np.asarray(rows[-1]['rotation'][-1])
        cosine = (np.trace(desired.T @ actual_rotation) - 1) * .5
        output['endpoint_orientation_deg'] = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return output


def pick_test(node, robot, backend):
    require(robot._request('reset_scene', {'fixture': 'pick'}, 10))
    node.pp_state(robot)
    begin = len(trace())
    wall = time.monotonic()
    output = dict(test='pick_red', backend=backend)
    try:
        if backend == 'sdk_sim':
            require(robot.pick('red', timeout=80))
        else:
            node.run_task()
        output['success'] = True
    except (RuntimeError, TimeoutError) as error:
        output.update(success=False, failure=str(error))
    output.update(metrics(trace()[begin:], None, None, None))
    output['wall_s'] = time.monotonic() - wall
    status = robot.status()
    output['placed'] = status['objects']['red']['sorted']
    output['placement_xy_mm'] = 1000 * float(np.linalg.norm(
        np.asarray(status['objects']['red']['xyz_m'][:2]) - [.452, -.15]))
    return output


class BenchPlatform(stack.Platform):
    def start(self):
        self.processes.start('simulation', [MUJOCO_PY, 'benchmark_sim.py'], stack=True)
        for name, entry, args in (
            ('joint_bridge', 'mujoco_joint_bridge.py', []),
            ('trajectory', 'trajectory_action_server.py', []),
            ('gripper', 'gripper_action_server.py', []),
            ('vision', 'vision_node.py', ['--color', 'all']),
            ('grasp_pose', 'grasp_pose_node.py', []),
        ):
            self.processes.start(name, [sys.executable, entry, *args], stack=True)
        self.processes.start('moveit', ['ros2', 'launch', str(ROOT / 'benchmark_sim.launch.py'),
                                       'arm_type:=nero', 'effector_type:=agx_gripper',
                                       'tcp_offset:=[0.157, 0.0, -0.0235, 0.0, 0.0, 0.0]'], stack=True)
        self.ready(45)
        sync_scene(self.node, baseline_acm=self.scene().allowed_collision_matrix)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    (ROOT / '.runtime' / 'platform').mkdir(exist_ok=True)
    stack.LOGS = RUN
    stack.NODES = stack.NODES - {'rviz'}
    processes, node = stack.Processes(), None
    with (ROOT / '.runtime' / 'platform' / 'lock').open('a') as sim_lock, (RUN / 'lock').open('a') as lock:
        for handle in (sim_lock, lock):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stack.reject_existing()
        for filename in ('physics.jsonl', 'summary.jsonl'):
            (RUN / filename).unlink(missing_ok=True)
        os.environ.update(NERO_BENCH_OUTPUT=str(RUN), TMPDIR=str(RUN),
                          PYTHONDONTWRITEBYTECODE='1', __GL_SHADER_DISK_CACHE='0')
        os.environ.pop('FASTDDS_ENVIRONMENT_FILE', None)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, processes.interrupt)
        try:
            stack.isolation(processes)
            os.environ['NERO_MOVEIT_ONLY'] = '0'  # Only this instrumented simulation instance.
            rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
            node = PickPlace('red')
            with NeroClient() as robot:
                BenchPlatform(processes, robot, node).start()
                # Unsafe real endpoints must not be visible in the private graph.
                if any('agx_arm_ctrl' in name for name in node.get_node_names()):
                    raise RuntimeError('AGX driver unexpectedly visible; benchmark cancelled')

                def record(result):
                    line = json.dumps(result, ensure_ascii=False)
                    with (RUN / 'summary.jsonl').open('a') as output:
                        print(line, file=output)
                    print(line, flush=True)

                for backend in ('sdk_sim', 'moveit'):
                    for name, mode, fixture in (
                        ('free_joint', 'joint', 'home'), ('free_pose', 'pose', 'home'),
                        ('straight', 'linear', 'home'), ('obstacle', 'joint', 'obstacle'),
                    ):
                        record(motion_test(node, robot, backend, name, mode, fixture))
                    record(pick_test(node, robot, backend))
        finally:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, signal.SIG_IGN)
            processes.close(list(processes.owned))
            if node:
                node.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
