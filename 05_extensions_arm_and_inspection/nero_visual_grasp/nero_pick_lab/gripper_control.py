"""Independent physical gripper control for the NERO lab."""

import math
import numpy as np

from grasp_node import PickFailure


OPEN_WIDTH = 0.072
CLOSE_WIDTH = 0.022

WIDTH_TOL = 0.0015
SPEED_TOL = 0.005
SETTLE_TIME = 0.8
STABLE_TIME = 0.06


def finger_state(lab):

    names = ("gripper_joint1", "gripper_joint2")

    q = np.array([
        lab.d.qpos[lab.m.joint(n).qposadr[0]]
        for n in names
    ])

    dq = np.array([
        lab.d.qvel[lab.m.joint(n).dofadr[0]]
        for n in names
    ])

    return q, dq


def measured_width(lab):

    q, _ = finger_state(lab)

    return float(q[0] - q[1])


def touching_fingers(lab, cube):

    return {
        i
        for contact in lab.d.contact
        if cube in contact.geom
        for i in contact.geom
        if i in lab.fingers
    }


def hold_gripper(lab):

    # Preserve the gripping command if both fingers
    # are already holding an object.
    if lab.held_cube() is not None:
        return

    q, _ = finger_state(lab)

    lab.d.ctrl[lab.grip] = np.clip(q[0], 0, 0.05)


def execute_gripper(lab, args):

    width = float(args["width_m"])
    color = args.get("color")

    if not math.isfinite(width):
        raise PickFailure(
            "invalid_request", "Nonfinite gripper width"
        )

    if not CLOSE_WIDTH <= width <= OPEN_WIDTH:
        raise PickFailure(
            "invalid_request",
            "Gripper width must be between 0.022 and 0.072 m"
        )

    if np.max(np.abs(lab.d.qvel[lab.v])) > 0.03:
        raise PickFailure(
            "invalid_request",
            "Arm must be stationary"
        )

    if lab.held_cube() is not None:
        raise PickFailure(
            "payload_held",
            "Payload release is not supported yet"
        )

    cube = None

    if color is not None:

        if color not in lab.cubes:
            raise PickFailure(
                "unknown_color", str(color)
            )

        if width != CLOSE_WIDTH:
            raise PickFailure(
                "invalid_request",
                "Target contact is allowed only during closing"
            )

        if width >= measured_width(lab) - WIDTH_TOL:
            raise PickFailure(
                "invalid_request",
                "Open the gripper before target grasping"
            )

        cube = lab.cubes[color]

    command = width / 2

    if lab.m.actuator_ctrllimited[lab.grip]:

        lower, upper = lab.m.actuator_ctrlrange[lab.grip]

        if not lower <= command <= upper:
            raise PickFailure(
                "joint_limits", "Gripper control outside range"
            )

    lab.hold()

    arm_target = lab.target.copy()
    dt = float(lab.m.opt.timestep)

    stable_steps = 0
    required_steps = math.ceil(STABLE_TIME / dt)

    lab.phase("EXECUTING")

    start = float(lab.d.time)

    try:

        lab.checkpoint()
        lab.d.ctrl[lab.grip] = command

        for _ in range(math.ceil(SETTLE_TIME / dt)):

            lab.step(
                arm_target,
                permitted=cube,
                carrying=False
            )

            lab.checkpoint()

            q, dq = finger_state(lab)

            actual = float(q[0] - q[1])

            reached = (
                abs(actual - width) <= WIDTH_TOL
            )

            stationary = (
                np.max(np.abs(dq)) <= SPEED_TOL
            )

            contacts = (
                touching_fingers(lab, cube)
                if cube is not None else set()
            )

            grasped = contacts == lab.fingers

            if cube is None:
                satisfied = reached and stationary
            else:
                satisfied = grasped and stationary

            stable_steps = (
                stable_steps + 1 if satisfied else 0
            )

            if stable_steps >= required_steps:

                return {
                    "requested_width_m": width,
                    "actual_width_m": actual,
                    "finger_positions_m": q.tolist(),
                    "reached_goal": bool(reached),
                    "both_fingers_contact": bool(grasped),
                    "contact_count": len(contacts),
                    "target_color": color,
                    "actuator_force_n": float(
                        lab.d.actuator_force[lab.grip]
                    ),
                    "duration_sim_s": (
                        float(lab.d.time) - start
                    ),
                }

        if cube is not None:
            raise PickFailure(
                "grasp_unstable",
                "Stable bilateral contact not established"
            )

        raise PickFailure(
            "tracking_error",
            f"Gripper width error: "
            f"{abs(measured_width(lab)-width):.5f} m"
        )

    except Exception:

        hold_gripper(lab)
        raise
