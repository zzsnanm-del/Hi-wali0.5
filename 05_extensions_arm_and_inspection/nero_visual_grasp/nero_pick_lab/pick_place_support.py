import math
import numpy as np
import mujoco as mj

from grasp_node import PickFailure
from gripper_control import finger_state, hold_gripper


def set_context(lab, args):

    mode = args["mode"]
    color = args.get("color")

    if mode not in (
        "none", "approach", "lift", "carry", "place"
    ):
        raise PickFailure("invalid_request", "Invalid phase")

    held = lab.held_cube()

    if mode == "none":
        if held is not None:
            raise PickFailure("payload_held", "Object still held")

        lab.pick_context = ("none", None)
        return {}

    if color not in lab.cubes:
        raise PickFailure("invalid_request", "Unknown cube")

    cube = lab.cubes[color]

    if mode == "approach":
        if held is not None:
            raise PickFailure("payload_held", "Expected empty gripper")
    elif held != cube:
        raise PickFailure("grasp_unstable", "Expected held cube")

    lab.pick_context = (mode, color)

    return {"mode": mode, "color": color}


class MotionGuard:

    def __init__(self, lab):

        self.lab = lab

        self.mode, self.color = getattr(
            lab, "pick_context", ("none", None)
        )

        self.cube = (
            lab.cubes[self.color]
            if self.color is not None else None
        )

        self.carrying = self.mode in (
            "lift", "carry", "place"
        )

        held = lab.held_cube()

        if self.carrying:
            if held != self.cube:
                raise PickFailure(
                    "grasp_unstable", "Payload missing"
                )
        elif held is not None:
            raise PickFailure(
                "payload_held", "Payload context required"
            )

        self.payload = lab.prepare_path(
            self.cube, self.carrying
        )

        self.start_tcp = lab.d.site_xpos[lab.tcp].copy()

        self.start_cube = (
            lab.xyz(self.color)
            if self.color is not None else None
        )

        self.table = lab.m.geom("workbench").id

        self.lost_steps = 0

    def position_payload(self, data):

        if self.payload is None:
            return

        free, offset, relative = self.payload

        r = data.site_xmat[
            self.lab.tcp
        ].reshape(3, 3)

        data.qpos[free:free+3] = (
            data.site_xpos[self.lab.tcp] + r @ offset
        )

        mj.mju_mat2Quat(
            data.qpos[free+3:free+7],
            np.ascontiguousarray(
                (r @ relative).ravel()
            )
        )

        mj.mj_fwdPosition(self.lab.m, data)

    def payload_collision(self, data):

        if not self.carrying:
            return

        lab = self.lab

        for contact in data.contact:

            ids = set(contact.geom)

            if self.cube not in ids:
                continue

            other = next(iter(ids - {self.cube}))

            if other in lab.fingers:
                continue

            limit = (
                0.0 if other == lab.obstacle
                else -0.00035
            )

            if contact.dist > limit:
                continue

            # Allow only shallow initial support contact
            # while lifting the cube from the workbench.
            if other == self.table and self.mode == "lift":

                minimum_z = (
                    lab.cfg["surface_z"]
                    + lab.cfg["cube_edge_m"]/2
                    - 0.003
                )

                if (
                    contact.dist >= -0.001
                    and data.geom_xpos[self.cube][2] >= minimum_z
                ):
                    continue

            raise PickFailure(
                "collision",
                "Payload intersects "
                + lab.m.geom(other).name
            )

    def check_plan(self, data):

        self.position_payload(data)
        self.payload_collision(data)

        if self.mode in ("lift", "place"):

            delta = (
                data.site_xpos[self.lab.tcp]
                - self.start_tcp
            )

            if np.linalg.norm(delta[:2]) > 0.004:
                raise PickFailure(
                    "planning_failed",
                    "Lift/place must be vertical"
                )

            if self.mode == "lift" and delta[2] < -0.002:
                raise PickFailure(
                    "planning_failed", "Invalid lift direction"
                )

            if self.mode == "place" and delta[2] > 0.002:
                raise PickFailure(
                    "planning_failed", "Invalid place direction"
                )

    def step(self, q):

        lab = self.lab

        lab.step(
            q,
            permitted=self.cube,
            carrying=self.carrying
        )

        self.payload_collision(lab.d)

        if self.carrying:

            if lab.held_cube() != self.cube:
                self.lost_steps += 1
            else:
                self.lost_steps = 0

            if (
                self.lost_steps * lab.m.opt.timestep
                > 0.06
            ):
                raise PickFailure(
                    "grasp_unstable", "Payload contact lost"
                )

            _, offset, _ = self.payload

            r = lab.d.site_xmat[
                lab.tcp
            ].reshape(3, 3)

            expected = (
                lab.d.site_xpos[lab.tcp] + r @ offset
            )

            if np.linalg.norm(
                lab.xyz(self.color)-expected
            ) > 0.012:
                raise PickFailure(
                    "grasp_unstable", "Payload slipped"
                )

        elif self.mode == "approach":

            if np.linalg.norm(
                lab.xyz(self.color)-self.start_cube
            ) > 0.008:
                raise PickFailure(
                    "collision", "Target displaced"
                )

    def finish(self):

        if (
            self.carrying
            and self.lab.held_cube() != self.cube
        ):
            raise PickFailure(
                "grasp_unstable", "Payload not held at endpoint"
            )


def release_payload(lab, args):

    color = args["color"]

    if color not in lab.cubes:
        raise PickFailure("invalid_request", "Unknown cube")

    cube = lab.cubes[color]

    if getattr(lab, "pick_context", None) != ("place", color):
        raise PickFailure("invalid_request", "Not in place phase")

    if lab.held_cube() != cube:
        raise PickFailure("grasp_unstable", "Payload missing")

    drop = np.asarray(
        lab.cfg["targets"][color]["drop_xy"]
    )

    actual = lab.xyz(color)

    floor = (
        lab.cfg["surface_z"]
        + lab.cfg["cube_edge_m"]/2
    )

    if (
        np.linalg.norm(actual[:2]-drop) > 0.035
        or not floor-0.003 <= actual[2] <= floor+0.035
        or np.max(np.abs(lab.d.qvel[lab.v])) > 0.03
    ):
        raise PickFailure(
            "invalid_request", "Unsafe release position"
        )

    lab.hold()
    lab.phase("EXECUTING")

    try:

        lab.checkpoint()
        lab.d.ctrl[lab.grip] = 0.036

        lab.settle(0.6, permitted=cube)

        if lab.held_cube() is not None:
            raise PickFailure(
                "grasp_unstable", "Release failed"
            )

        if not lab.is_sorted(color):
            raise PickFailure(
                "placement_error", "Cube outside drop zone"
            )

        lab.pick_context = ("approach", color)

        q, _ = finger_state(lab)

        return {
            "released": True,
            "sorted": True,
            "width_m": float(q[0]-q[1]),
            "object_xyz_m": lab.xyz(color).tolist()
        }

    except Exception:
        hold_gripper(lab)
        raise
