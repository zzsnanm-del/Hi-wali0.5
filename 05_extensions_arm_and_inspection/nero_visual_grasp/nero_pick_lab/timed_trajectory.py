"""Execute externally planned joint trajectories in MuJoCo."""

import math
import numpy as np
import mujoco as mj

from grasp_node import PickFailure
from pick_place_support import MotionGuard


JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]

START_TOL = 0.01
PATH_TOL = 0.10
GOAL_TOL = 0.02
GOAL_TIME_TOL = 0.5


class TimedTrajectory:

    def __init__(self, args):

        names = args["joint_names"]

        if len(names) != 7 or set(names) != set(JOINT_NAMES):
            raise PickFailure(
                "invalid_joints", "Expected joint1 to joint7"
            )

        order = [names.index(name) for name in JOINT_NAMES]
        points = args["points"]

        if not 2 <= len(points) <= 10000:
            raise PickFailure(
                "invalid_trajectory", "Invalid point count"
            )

        self.times = np.array(
            [p["time_s"] for p in points], dtype=float
        )

        if (
            not np.all(np.isfinite(self.times))
            or abs(self.times[0]) > 1e-8
            or np.any(np.diff(self.times) <= 0)
            or self.times[-1] > 60
        ):
            raise PickFailure(
                "invalid_trajectory", "Invalid timestamps"
            )

        self.q = self.read_vectors(
            points, "positions", order, required=True
        )

        self.dq = self.read_vectors(
            points, "velocities", order
        )

        self.ddq = self.read_vectors(
            points, "accelerations", order
        )

        if self.ddq is not None and self.dq is None:
            raise PickFailure(
                "invalid_trajectory", "Missing velocities"
            )

        if self.dq is not None:
            if np.max(np.abs(self.dq[-1])) > 1e-4:
                raise PickFailure(
                    "invalid_trajectory",
                    "Nonzero terminal velocity"
                )

        self.duration = float(self.times[-1])

        self.coefficients = []

        for i, h in enumerate(np.diff(self.times)):

            p0, p1 = self.q[i:i+2]

            if self.dq is None:

                c = [p0, p1 - p0]

            elif self.ddq is None:

                v0, v1 = self.dq[i:i+2] * h
                d = p1 - p0

                c = [
                    p0,
                    v0,
                    3*d - 2*v0 - v1,
                    -2*d + v0 + v1,
                ]

            else:

                v0, v1 = self.dq[i:i+2] * h
                a0, a1 = self.ddq[i:i+2] * h*h

                c0 = p0
                c1 = v0
                c2 = a0 / 2

                d = p1 - c0 - c1 - c2
                v = v1 - c1 - 2*c2
                a = a1 - 2*c2

                c = [
                    c0,
                    c1,
                    c2,
                    10*d - 4*v + 0.5*a,
                    -15*d + 7*v - a,
                    6*d - 3*v + 0.5*a,
                ]

            self.coefficients.append(np.asarray(c))

    @staticmethod
    def read_vectors(points, key, order, required=False):

        vectors = [p.get(key, []) for p in points]

        if not required and all(len(v) == 0 for v in vectors):
            return None

        if any(len(v) != 7 for v in vectors):
            raise PickFailure(
                "invalid_trajectory", f"Invalid {key}"
            )

        values = np.asarray(vectors, dtype=float)[:, order]

        if not np.all(np.isfinite(values)):
            raise PickFailure(
                "invalid_trajectory", f"Nonfinite {key}"
            )

        return values

    def sample(self, t):

        if t <= 0:
            return self.q[0].copy()

        if t >= self.duration:
            return self.q[-1].copy()

        i = np.searchsorted(
            self.times, t, side="right"
        ) - 1

        h = self.times[i+1] - self.times[i]
        s = (t - self.times[i]) / h

        result = np.zeros(7)

        for c in reversed(self.coefficients[i]):
            result = result*s + c

        return result


def execute_timed_trajectory(lab, args):

    lab.external_trajectory_feedback = None

    def feedback(q, elapsed):
        lab.external_trajectory_feedback = {
            "time_s": float(elapsed),
            "desired": q.tolist(),
            "actual": lab.d.qpos[lab.q].tolist(),
        }


    trajectory = TimedTrajectory(args)

    guard = MotionGuard(lab)

    if any(p.get("effort") for p in args["points"]):
        raise PickFailure(
            "invalid_trajectory",
            "Effort trajectories are not supported"
        )

    actual = lab.d.qpos[lab.q].copy()

    start_error = float(np.max(np.abs(
        actual - trajectory.q[0]
    )))

    if start_error > START_TOL:
        raise PickFailure(
            "start_state_mismatch",
            f"Start error {start_error:.5f} rad"
        )

    dt = float(lab.m.opt.timestep)

    if np.any(np.diff(trajectory.times) < dt):
        raise PickFailure(
            "invalid_trajectory",
            "Trajectory points are too close in time"
        )

    steps = math.ceil(trajectory.duration / dt)

    times = np.minimum(
        np.arange(steps + 1) * dt,
        trajectory.duration
    )

    samples = np.array([
        trajectory.sample(t) for t in times
    ])

    # Check both execution samples and original knots.
    check_times = np.unique(
        np.r_[times, trajectory.times]
    )

    lab.phase("PLANNING")

    lab.check_path(
        actual, trajectory.q[0],
        guard.cube, guard.payload
    )

    data = lab.plan_data

    min_sigma = float("inf")

    for t in check_times:

        lab.checkpoint()

        q = trajectory.sample(t)

        if not np.all(np.isfinite(q)):
            raise PickFailure(
                "invalid_trajectory", "Nonfinite sample"
            )

        if (
            np.any(q < lab.bounds[:, 0])
            or np.any(q > lab.bounds[:, 1])
        ):
            raise PickFailure(
                "joint_limits", "Trajectory exceeds limits"
            )

        data.qpos[lab.q] = q
        mj.mj_fwdPosition(lab.m, data)

        guard.check_plan(data)
        pair = lab.bad_contact(
            data, guard.cube, guard.carrying
        )

        if pair:
            raise PickFailure(
                "planning_failed",
                f"Trajectory intersects {pair}"
            )

        sigma = float(np.linalg.svd(
            lab.jacobian(data),
            compute_uv=False
        )[-1])

        min_sigma = min(min_sigma, sigma)

        if sigma < lab.cfg["min_jacobian_sigma"]:
            raise PickFailure(
                "singularity",
                f"Jacobian sigma={sigma:.5f}"
            )

    # Execute using the original MoveIt time sequence.
    lab.phase("EXECUTING")

    start_sim = float(lab.d.time)
    max_error = 0.0

    for q in samples[1:]:

        guard.step(q)
        feedback(q, lab.d.time - start_sim)

        error = float(np.max(np.abs(
            q - lab.d.qpos[lab.q]
        )))

        max_error = max(max_error, error)

        if error > PATH_TOL:
            raise PickFailure(
                "tracking_error",
                f"Path error {error:.5f} rad"
            )

    lab.target = trajectory.q[-1].copy()

    end_sim = float(lab.d.time)

    # Allow a limited terminal settling interval.
    for i in range(math.ceil(GOAL_TIME_TOL / dt) + 1):

        final_error = float(np.max(np.abs(
            lab.target - lab.d.qpos[lab.q]
        )))

        speed = float(np.max(np.abs(
            lab.d.qvel[lab.v]
        )))

        if final_error <= GOAL_TOL and speed <= 0.05:

            guard.finish()
            return {
                "planned_duration_s": trajectory.duration,
                "trajectory_sim_duration_s": end_sim-start_sim,
                "total_sim_duration_s": float(lab.d.time)-start_sim,
                "max_tracking_error_rad": max_error,
                "joint_error_rad": final_error,
                "min_jacobian_sigma": min_sigma,
                "trajectory_points": len(trajectory.times),
            }

        if i < math.ceil(GOAL_TIME_TOL / dt):
            guard.step(lab.target)
            feedback(lab.target, lab.d.time - start_sim)

    raise PickFailure(
        "tracking_error",
        f"Final error {final_error:.5f} rad"
    )
