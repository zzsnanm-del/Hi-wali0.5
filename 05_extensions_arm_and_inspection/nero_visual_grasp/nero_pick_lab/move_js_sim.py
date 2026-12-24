"""Headless, instrumented MuJoCo worker. No hardware transport can be opened here."""
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

import mujoco as mj
import numpy as np
sys.path.append("/usr/lib/python3/dist-packages")
import rclpy

from grasp_node import Lab, PickFailure, asset_path
from robot_control import MotionInterrupted, RobotControl
from timed_trajectory import GOAL_TIME_TOL, GOAL_TOL, PATH_TOL, START_TOL, TimedTrajectory

ROOT = Path(__file__).resolve().parent


class MemoryCAN:
    """Receive real SDK-encoded frames in memory, with one latest target slot."""

    def __init__(self, *, config, comm_type):
        self.mode = False
        self.parts = {}
        self.latest = None
        self.updates = 0
        self.last_error = None

    def set_callback(self, _callback):
        pass

    def get_channel(self):
        return 'memory-only'

    def send(self, frame):
        if frame.is_extended_id or frame.dlc != 8:
            raise ValueError('Unexpected frame format')
        data = frame.data
        if frame.arbitration_id == 0x151:
            self.mode = data[1] == 1 and data[3] == 0xad
            return
        order = (0x155, 0x156, 0x157, 0x170)
        i = len(self.parts)
        if not self.mode or i >= len(order) or frame.arbitration_id != order[i]:
            raise ValueError('Unexpected JS position sequence')
        self.parts[frame.arbitration_id] = struct.unpack('>ii', data)[:1 if i == 3 else 2]
        if i == 3:
            self.latest = np.deg2rad(np.array([x for group in self.parts.values() for x in group]) * .001)
            self.parts.clear()
            self.updates += 1


def create_memory_sdk():
    """Replace the SDK factory entry in this process before constructing the driver."""
    sdk = Path(str(Path.home() / 'nero_vla/third_party/pyAgxArm')).resolve()
    sys.path.insert(0, str(sdk))
    # Use the already-installed python-can package for message objects only.
    sys.path.append(str(Path.home() / '.local/lib/python3.12/site-packages'))
    import can
    from pyAgxArm import AgxArmFactory, NeroFW, create_agx_arm_config
    from pyAgxArm.protocols.can_protocol.comms.comm_factory import CommsFactory

    def forbidden(*_args, **_kwargs):
        raise RuntimeError('Opening a CAN bus is forbidden in this worker')

    can.Bus = can.interface.Bus = forbidden
    CommsFactory.register_comm('can', 'impl', MemoryCAN)
    if CommsFactory.load_class('can', 'impl') is not MemoryCAN:
        raise RuntimeError('Memory-only transport registration failed')
    config = create_agx_arm_config(robot='nero', comm='can', channel='memory-only',
                                   firmeware_version=NeroFW.V112)
    arm = AgxArmFactory.create_arm(config)
    comm = arm.create_comm()
    if type(comm) is not MemoryCAN or arm.get_context().get_comm() is not comm:
        raise RuntimeError('Unexpected SDK transport')
    arm.set_joint_limits_enabled(True)
    return arm, comm


class MeasuredLab(Lab):
    def __init__(self):
        self.rows = None
        super().__init__(json.loads((ROOT / 'config.json').read_text()), asset_path(None))

    def sample(self):
        self.rows.append([float(self.d.time), time.monotonic(),
                          *self.d.qpos[self.q], *self.d.qvel[self.v]])

    def advance(self, q):
        super().advance(q)
        if self.rows is not None:
            self.sample()


class TestControl(RobotControl):
    def __init__(self, lab, node, output):
        super().__init__(lab, node, OrderedDict(), lambda _: None, None)
        self.output = output
        self.arm, self.transport = create_memory_sdk()

    def execute(self, task):
        if task['op'] != 'follow_trajectory':
            if task['op'] == 'reset_scene':
                return super().execute(task)
            raise PickFailure('unsupported', 'Only benchmark trajectory and reset are allowed')
        lab = self.lab
        trajectory = TimedTrajectory(task['args'])
        lab.rows = []
        sends = []
        stop = None
        lab.sample()
        first = len(lab.rows) - 1
        try:
            hz = task['args'].get('js_hz')
            if hz is None:
                return super().execute(task)
            self.precheck(trajectory, hz)
            first = len(lab.rows) - 1
            return self.stream(trajectory, hz, sends)
        except MotionInterrupted:
            lab.hold()
            stop = dict(wall=time.monotonic(), sim=float(lab.d.time))
            # Keep the position target latched and capture the deceleration after cancellation.
            for _ in range(round(.5 / lab.m.opt.timestep)):
                lab.advance(lab.target)
                time.sleep(lab.m.opt.timestep)
            raise
        finally:
            trace = dict(first=first, stop=stop, rows=lab.rows, sends=sends)
            lab.rows = None
            (self.output / 'trace.json').write_text(json.dumps(trace))

    def precheck(self, trajectory, hz):
        lab = self.lab
        if hz not in (20, 50, 100, 200):
            raise PickFailure('invalid_rate', 'Unsupported benchmark rate')
        actual = lab.d.qpos[lab.q]
        if np.max(np.abs(actual - trajectory.q[0])) > START_TOL:
            raise PickFailure('start_state_mismatch', 'Start outside tolerance')
        lab.prepare_path(None, False)
        grid = np.r_[np.arange(0, trajectory.duration, lab.m.opt.timestep),
                     np.arange(0, trajectory.duration, 1 / hz), trajectory.times]
        for t in np.unique(grid):
            lab.checkpoint()
            q = trajectory.sample(t)
            if np.any(q < lab.bounds[:, 0]) or np.any(q > lab.bounds[:, 1]):
                raise PickFailure('joint_limits', 'Reference outside limits')
            lab.plan_data.qpos[lab.q] = q
            mj.mj_fwdPosition(lab.m, lab.plan_data)
            if pair := lab.bad_contact(lab.plan_data):
                raise PickFailure('planning_failed', pair)
            sigma = np.linalg.svd(lab.jacobian(lab.plan_data), compute_uv=False)[-1]
            if sigma < lab.cfg['min_jacobian_sigma']:
                raise PickFailure('singularity', 'Reference below Jacobian limit')

    def stream(self, trajectory, hz, sends):
        lab = self.lab
        dt = lab.m.opt.timestep
        schedule = np.r_[np.arange(0., trajectory.duration, 1 / hz), trajectory.duration]
        next_index = 0
        self.set_state('EXECUTING')
        wall = time.monotonic()
        sim = lab.d.time
        while True:
            lab.checkpoint()
            elapsed = time.monotonic() - wall
            due = np.searchsorted(schedule, elapsed, side='right') - 1
            if due >= next_index:
                count = self.transport.updates
                self.arm.move_js(trajectory.sample(schedule[due]).tolist())
                if self.transport.updates != count + 1 or self.transport.latest is None:
                    raise PickFailure('transport', 'Incomplete SDK target')
                sends.append([int(due), float(schedule[due]), time.monotonic()-wall, float(lab.d.time-sim)])
                lab.target = self.transport.latest.copy()
                next_index = due + 1
            lab.step(lab.target)
            passed = lab.d.time - sim
            error = np.max(np.abs(lab.d.qpos[lab.q] - trajectory.sample(passed)))
            if error > PATH_TOL:
                raise PickFailure('tracking_error', f'Reference error {error:.4f} rad')
            if next_index == len(schedule):
                if (np.max(np.abs(lab.d.qpos[lab.q] - trajectory.q[-1])) <= GOAL_TOL
                        and np.max(np.abs(lab.d.qvel[lab.v])) <= .05):
                    return {'expected_targets': len(schedule)}
                if elapsed > trajectory.duration + GOAL_TIME_TOL:
                    raise PickFailure('tracking_error', 'Terminal settle timeout')
            if passed > trajectory.duration + GOAL_TIME_TOL + 1 or elapsed > trajectory.duration + 2:
                raise PickFailure('timeout', 'Simulation execution took too long')


def main():
    output = Path(os.environ['NERO_MOVE_JS_OUTPUT']).resolve()
    if (os.environ.get('ROS_DOMAIN_ID') != '108'
            or os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE') != 'LOCALHOST'
            or not os.environ.get('ROS_DISCOVERY_SERVER', '').startswith('127.0.0.1:')
            or output != ROOT / '.runtime' / 'move_js'):
        raise SystemExit('Start only through move_js_benchmark.py')
    rclpy.init(args=[])
    node = rclpy.create_node('nero_grasp_lab')
    lab = MeasuredLab()
    control = TestControl(lab, node, output)
    dt = lab.m.opt.timestep
    next_step = time.monotonic()
    last_poll = 0.

    def checkpoint():
        nonlocal last_poll
        if not rclpy.ok():
            raise MotionInterrupted('stopped', 'Worker closing')
        now = time.monotonic()
        if now - last_poll >= .002:
            last_poll = now
            rclpy.spin_once(node, timeout_sec=0.)
        control.check_abort()

    def pace(_lab):
        nonlocal next_step
        now = time.monotonic()
        next_step = max(next_step + dt, now - 2 * dt)
        if next_step > now:
            time.sleep(next_step - now)

    lab.on_checkpoint, lab.on_step, lab.on_phase = checkpoint, pace, control.set_state
    try:
        while rclpy.ok():
            checkpoint()
            if control.pending:
                control.run_pending()
            else:
                lab.advance(lab.target)
                pace(lab)
    except (KeyboardInterrupt, MotionInterrupted):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
