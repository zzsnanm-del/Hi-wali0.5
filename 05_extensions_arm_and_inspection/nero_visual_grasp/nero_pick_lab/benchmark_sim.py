"""Benchmark-only MuJoCo entry points and physics-step measurements."""
import json
import os
from pathlib import Path

os.environ['MUJOCO_GL'] = 'egl'
import mujoco as mj
import numpy as np

from grasp_node import Lab, asset_path
import robot_control
import ros_interface

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / 'config.json').read_text())
# This fixture places clean endpoints on opposite sides of the original obstacle.
OBSTACLE_START = [.002219856, .208528686, .240608461, 1.611378645, .010508930, .242473147, 1.050345543]


class MeasuredLab(Lab):
    def __init__(self):
        self.samples = None
        super().__init__(CONFIG, asset_path(None))
        self.obstacle_geoms = [
            i for i in range(self.m.ngeom)
            if self.m.body_rootid[self.m.geom_bodyid[i]] == self.robot
            and (self.m.geom_contype[i] or self.m.geom_conaffinity[i])
        ]
        self.obstacle_peers = set(self.obstacle_geoms) | {self.cubes['red']}

    def sample(self):
        # mj_step advances qpos before updating position-dependent fields.
        mj.mj_fwdPosition(self.m, self.d)
        # Count new contact episodes, not physics samples or contact manifold points.
        pairs = set()
        for contact in self.d.contact:
            a, b = map(int, contact.geom)
            if self.obstacle in (a, b) and contact.dist <= 0:
                peer = b if a == self.obstacle else a
                if peer in self.obstacle_peers:
                    pairs.add(peer)
        xyz = self.d.site_xpos[self.tcp].copy()
        rotation = self.d.site_xmat[self.tcp].reshape(3, 3).copy()
        self.samples.append((float(self.d.time), self.d.qpos[self.q].copy(),
                             self.d.qvel[self.v].copy(), xyz, rotation,
                             self.xyz('red')[2], self.held_cube() == self.cubes['red']))
        self.contact_episodes += len(pairs - self.contacts)
        self.contacts = pairs
        if self.measure_clearance:
            for geom in self.obstacle_geoms:
                distance = mj.mj_geomDistance(self.m, self.d, geom, self.obstacle, 1., None)
                self.clearance = min(self.clearance, distance)

    def advance(self, q):
        super().advance(q)
        if self.samples is not None:
            self.sample()


class BenchmarkControl(robot_control.RobotControl):
    def __init__(self, *args):
        super().__init__(*args)
        self.trace = Path(os.environ['NERO_BENCH_OUTPUT']) / 'physics.jsonl'
        self.fixture = 'home'

    def execute(self, task):
        op, args = task['op'], task['args']
        lab = self.lab
        if op == 'reset_scene':
            self.fixture = args.get('fixture', 'home')
            result = super().execute(task)
            if self.fixture == 'obstacle':
                lab.d.qpos[lab.q] = lab.target = np.array(OBSTACLE_START)
                lab.d.qvel[lab.v] = 0
                lab.d.ctrl[lab.a] = lab.target
                mj.mj_forward(lab.m, lab.d)
                lab.settle(.24)
            return result
        lab.samples = []
        lab.contact_episodes = 0
        lab.contacts = set()
        lab.clearance = 1.
        lab.measure_clearance = self.fixture == 'obstacle'
        lab.sample()
        failure = None
        try:
            if op == 'move_pose' and args.get('linear'):
                q = np.asarray(args['quaternion_xyzw'])
                mat = np.empty(9)
                mj.mju_quat2Mat(mat, q[[3, 0, 1, 2]])
                dx, dr = lab.move(args['xyz'], mat.reshape(3, 3), straight=True)
                return dict(position_error_m=dx, orientation_error_deg=dr)
            return super().execute(task)
        except Exception as error:
            failure = str(error)
            raise
        finally:
            samples, lab.samples = lab.samples, None
            result = self.summarize(samples)
            result.update(op=op, failure=failure, obstacle_contact_episodes=lab.contact_episodes,
                          clearance_m=lab.clearance if lab.measure_clearance else None)
            with self.trace.open('a') as output:
                print(json.dumps(result), file=output)

    def summarize(self, samples):
        t, q, velocity, xyz, rotation, z, held = zip(*samples)
        positions = np.array(xyz)
        dt = self.lab.m.opt.timestep
        dv = np.diff(velocity, axis=0) / dt
        jerk = np.diff(dv, axis=0) / dt
        return dict(
            physics_s=t[-1]-t[0],
            peak_speed=float(np.max(np.abs(velocity))),
            peak_accel=float(np.max(np.abs(dv))) if len(dv) else 0.,
            rms_jerk=float(np.sqrt(np.mean(jerk**2))) if len(jerk) else 0.,
            path_m=float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
            max_step_rad=float(np.max(np.abs(np.diff(q, axis=0)))) if len(q) > 1 else 0.,
            xyz=positions.tolist() if self.fixture != 'pick' else [],
            rotation=[r.tolist() for r in rotation] if self.fixture != 'pick' else [],
            red_held=any(held), red_lift_m=max(z)-z[0], red_sorted=self.lab.is_sorted('red'),
        )


def main():
    output = Path(os.environ['NERO_BENCH_OUTPUT']).resolve()
    if (os.environ.get('ROS_DOMAIN_ID') != '108' or
            not os.environ.get('ROS_DISCOVERY_SERVER', '').startswith('127.0.0.1:') or
            os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE') != 'LOCALHOST' or
            not output.is_relative_to(ROOT / '.runtime' / 'bench')):
        raise SystemExit('Start via benchmark_motion.py in its private simulation graph')
    robot_control.RobotControl = BenchmarkControl
    ros_interface.run(MeasuredLab(), output)


if __name__ == '__main__':
    main()
