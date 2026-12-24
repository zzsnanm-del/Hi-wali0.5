"""Single-owner command dispatch for the persistent MuJoCo laboratory."""
import json
import math
import os
import time
from collections import OrderedDict
from uuid import uuid4

import mujoco as mj
import numpy as np
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from std_srvs.srv import Trigger

from grasp_node import CAMERA, FRAME, PickFailure
from timed_trajectory import execute_timed_trajectory
from gripper_control import execute_gripper
from pick_place_support import set_context, release_payload

CONTROL = "/nero_lab/control"
MOTIONS = {"home", "move_pose", "move_joints", "pick", "follow_trajectory", "set_gripper", "set_context", "release_payload"}
SCENE_EDITS = {"reset_scene", "move_cube"}
FAULTS = {"collision", "tracking_error", "grasp_unstable", "internal_error"}
CAMERA_HISTORY_SECONDS = 5.
VISION_WAIT_SECONDS = 5.


class MotionInterrupted(RuntimeError):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


def time_key(stamp):
    return stamp.sec, stamp.nanosec


class RobotControl:
    def __init__(self, lab, node, camera_frames, record_pick, observer):
        self.lab = lab
        self.moveit_only = os.environ.get("NERO_MOVEIT_ONLY") == "1"
        self.node = node
        self.camera_frames = camera_frames
        self.record_pick = record_pick
        self.observer = observer
        self.state = "IDLE"
        self.pending = None
        self.active = None
        self.abort = None
        self.last_result = None
        self.replies = OrderedDict()
        self.vision_key = None
        self.vision_detection = None
        self.scene_revision = 0
        self.results = node.create_publisher(String, f"{CONTROL}/result", 20)
        node.create_subscription(String, f"{CONTROL}/command", self.command, 20)
        node.create_service(Trigger, f"{CONTROL}/status", self.status)
        node.create_subscription(String, "/nero_lab/vision/detections", self.on_vision, 10)
        for color in lab.cubes:
            node.create_subscription(PoseStamped, f"/nero_lab/detections/{color}",
                                     lambda msg, key=color: self.legacy_detection(key, msg), 10)
        self.set_state("IDLE")

    def set_state(self, state):
        self.state = state
        if self.observer is None:
            return
        task = self.active or self.pending
        op = task["op"] if task else "-"
        self.observer.phase = "GRASPING" if state == "EXECUTING" and op in {"pick", "legacy_pick"} else state
        if task:
            self.observer.target = str(task["args"].get("color", op)).upper()

    def status(self, _request, response):
        lab = self.lab
        quaternion = np.empty(4)
        mj.mju_mat2Quat(quaternion, lab.d.site_xmat[lab.tcp])
        task = self.active or self.pending
        response.success = True
        response.message = json.dumps({
            "state": self.state,
            "current_target": {k: task[k] for k in ("id", "op", "args")} if task else None,
            "last_result": self.last_result,
            "joints_rad": lab.d.qpos[lab.q].tolist(),
            "joint_velocity_rad_s": lab.d.qvel[lab.v].tolist(),
            "tcp_pose": {"frame_id": FRAME, "xyz_m": lab.d.site_xpos[lab.tcp].tolist(),
                         "quaternion_xyzw": quaternion[[1, 2, 3, 0]].tolist()},
            "gripper_command": float(lab.d.ctrl[lab.grip]),
            "held_color": next(
                (
                    color for color, geom in lab.cubes.items()
                    if geom == lab.held_cube()
                ),
                None
            ),

            "gripper_joint_positions_m": [
                float(lab.d.qpos[
                    lab.m.jnt_qposadr[lab.m.joint(name).id]
                ])
                for name in ("gripper_joint1", "gripper_joint2")
            ],
            "gripper_joint_velocities_m_s": [
                float(lab.d.qvel[
                    lab.m.jnt_dofadr[lab.m.joint(name).id]
                ])
                for name in ("gripper_joint1", "gripper_joint2")
            ],
            "object_quaternion_xyzw": {
                color: lab.d.xquat[
                    lab.m.body(color).id
                ][[1, 2, 3, 0]].tolist()
                for color in lab.cubes
            },

            "objects": {color: {"xyz_m": lab.xyz(color).tolist(), "sorted": lab.is_sorted(color)}
                        for color in lab.cubes},
            "scene_revision": self.scene_revision,
            "sim_time_s": lab.d.time,
            "trajectory_feedback": (
                getattr(lab, "external_trajectory_feedback", None)
                if self.active
                and self.active["op"] == "follow_trajectory"
                and self.state == "EXECUTING"
                else None
            ),
        })
        return response

    def reply(self, task, success, reason="", detail="", **data):
        result = dict(id=task["id"], op=task["op"], success=success,
                      reason=reason, detail=detail, **data)
        if not task.get("legacy"):
            self.replies[task["id"]] = result
            if len(self.replies) > 64:
                self.replies.popitem(last=False)
            self.results.publish(String(data=json.dumps(result)))
        return result

    def pick_result(self, task, result):
        if task["op"] in {"legacy_pick", "pick"}:
            self.record_pick(dict(color=task["args"]["color"], success=result["success"],
                                  reason=result["reason"], detail=result["detail"]))

    def stop_active(self, reason):
        self.lab.hold()
        if self.state != "ERROR":
            self.set_state("STOPPED")
        if self.active:
            self.abort = reason
        if self.pending:
            task, self.pending = self.pending, None
            result = self.reply(task, False, reason, "Stopped before execution")
            self.last_result = result
            self.pick_result(task, result)

    def command(self, msg):
        try:
            task = json.loads(msg.data)
            request_id, op = task["id"], task["op"]
            if not isinstance(request_id, str) or not 0 < len(request_id) <= 80 or not isinstance(op, str):
                return
        except (ValueError, KeyError, TypeError):
            return
        if request_id in self.replies:
            self.results.publish(String(data=json.dumps(self.replies[request_id])))
            return
        if any(t and t["id"] == request_id for t in (self.active, self.pending)):
            return

        args = task.get("args", {})
        requested_timeout = task.get("timeout_s", 60)
        task = {"id": request_id, "op": op}
        if not isinstance(args, dict):
            self.reply(task, False, "invalid_request", "Expected command arguments")
            return
        if op == "stop":
            self.stop_active("stopped")
            self.reply(task, True, detail="Arm hold requested; gripper command preserved")
            return
        if op == "cancel":
            target_id = args.get("target_id")
            if any(t and t["id"] == target_id for t in (self.active, self.pending)):
                self.stop_active("cancelled")
                self.reply(task, True, detail="Command cancelled")
            else:
                self.reply(task, False, "not_active", "Command is no longer active")
            return
        if self.moveit_only and op in {"home", "move_pose", "move_joints", "pick"}:
            self.reply(task, False, "moveit_required", "Use the MoveIt platform")
            return
        if op not in MOTIONS | SCENE_EDITS:
            self.reply(task, False, "unknown_command", op)
            return
        if op == "pick" and (not isinstance(args.get("color"), str) or args["color"] not in self.lab.cubes):
            self.reply(task, False, "unknown_color", "Choose red, green or blue")
            return
        try:
            timeout = float(requested_timeout)
            if not math.isfinite(timeout) or not 0 < timeout <= 300:
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            self.reply(task, False, "invalid_timeout", "Expected a timeout in (0, 300] seconds")
            return
        self.accept(dict(id=request_id, op=op, args=args, deadline=time.monotonic() + timeout))

    def accept(self, task):
        if self.active or self.pending:
            result = self.reply(task, False, "busy", "Another command is active")
        elif self.state == "ERROR" and task["op"] != "reset_scene":
            result = self.reply(task, False, "reset_required", "Reset the scene to recover from the motion fault")
        elif self.state == "STOPPED" and task["op"] not in {"home", "reset_scene"}:
            result = self.reply(task, False, "resume_required", "Use home or reset_scene to leave STOPPED")
        else:
            self.pending = task
            return
        if task.get("legacy"):
            self.pick_result(task, result)

    def legacy_detection(self, color, msg):
        if self.moveit_only:
            return
        p = msg.pose.position
        self.accept(dict(id=uuid4().hex, op="legacy_pick", legacy=True,
                         args={"color": color, "frame": msg.header.frame_id,
                               "stamp": time_key(msg.header.stamp), "xyz": (p.x, p.y, p.z)},
                         deadline=time.monotonic() + 60.))

    def camera_pose(self, key):
        captured = self.camera_frames.get(key)
        if captured is None or time.monotonic() - captured[0] > CAMERA_HISTORY_SECONDS:
            raise PickFailure("camera_time_error", "Use a matching wrist image stamp from the last 5 seconds")
        return captured[1]

    def on_vision(self, msg):
        if self.vision_key is None:
            return
        try:
            data = json.loads(msg.data)
            key = tuple(data["stamp"])
            if (len(key) != 2 or any(type(value) is not int for value in key)
                    or key <= self.vision_key or data["frame_id"] != CAMERA):
                return
            pose = self.camera_pose(key)
            for item in data["detections"]:
                if item["color"] == self.active["args"]["color"]:
                    point = np.asarray(item["camera_xyz"], dtype=float)
                    if point.shape == (3,) and np.all(np.isfinite(point)):
                        self.vision_detection = (key, point, pose)
                        self.vision_key = key
                    return
        except (KeyError, TypeError, ValueError, PickFailure):
            return

    def check_abort(self):
        if self.active is None:
            return
        if self.abort:
            raise MotionInterrupted(self.abort, "Trajectory interrupted; arm is holding its position")
        if time.monotonic() >= self.active["deadline"]:
            raise MotionInterrupted("timeout", "Execution deadline expired; arm is holding its position")

    def joint_move(self, angles):
        held = self.lab.held_cube()
        return self.lab.move_joints(angles, permitted=held, carrying=held is not None)

    def visual_pick(self, color):
        lab = self.lab
        if lab.is_sorted(color):
            raise PickFailure("already_sorted", color)
        if lab.held_cube() is not None:
            raise PickFailure("payload_held", "The gripper already holds a cube")
        # Return the wrist to its observation pose by joint motion, retaining the scene.
        if np.max(np.abs(lab.d.qpos[lab.q] - lab.home)) > .005:
            self.joint_move(lab.home)
            lab.settle(.16)
        self.set_state("PLANNING")
        self.vision_key = time_key(self.node.get_clock().now().to_msg())
        self.vision_detection = None
        deadline = time.monotonic() + VISION_WAIT_SECONDS
        try:
            while self.vision_detection is None:
                if time.monotonic() >= deadline:
                    raise PickFailure("vision_timeout", f"No fresh OpenCV detection for {color}")
                lab.step(lab.target)
            key, xyz, pose = self.vision_detection
            self.camera_pose(key)
        finally:
            self.vision_key = None
            self.vision_detection = None
        error = lab.pick(color, CAMERA, xyz, camera_pose=pose)
        return {"placement_error_m": error, "image_stamp": list(key)}

    def execute(self, task):
        args, op = task["args"], task["op"]
        lab = self.lab
        if op == "home":
            return {"joint_error_rad": self.joint_move(lab.home)}
        if op == "set_context":
            return set_context(lab, args)
        if op == "release_payload":
            return release_payload(lab, args)
        if op == "set_gripper":
            return execute_gripper(lab, args)
        if op == "follow_trajectory":
            return execute_timed_trajectory(lab, args)
        if op == "move_joints":
            return {"joint_error_rad": self.joint_move(args.get("angles"))}
        if op == "move_pose":
            xyz = np.asarray(args.get("xyz"), dtype=float)
            q = np.asarray(args.get("quaternion_xyzw"), dtype=float)
            if xyz.shape != (3,) or q.shape != (4,) or not np.all(np.isfinite(np.r_[xyz, q])):
                raise PickFailure("invalid_pose", "Expected finite world XYZ and an XYZW quaternion")
            length = float(np.linalg.norm(q))
            if not math.isfinite(length) or length < 1e-9:
                raise PickFailure("invalid_pose", "Quaternion must be nonzero")
            matrix = np.empty(9)
            mj.mju_quat2Mat(matrix, q[[3, 0, 1, 2]] / length)
            held = lab.held_cube()
            dx, dr = lab.move(xyz, matrix.reshape(3, 3), permitted=held, carrying=held is not None)
            return {"position_error_m": dx, "orientation_error_deg": dr}
        if op == "pick":
            return self.visual_pick(args["color"])
        if op == "legacy_pick":
            pose = self.camera_pose(args["stamp"]) if args["frame"] == CAMERA else None
            error = lab.pick(args["color"], args["frame"], args["xyz"], camera_pose=pose)
            return {"placement_error_m": error}
        if op == "move_cube":
            return self.move_cube(args)
        # An explicit scene edit can write physical positions directly.
        self.set_state("EXECUTING")
        on_step, checkpoint = lab.on_step, lab.on_checkpoint
        lab.on_step = lab.on_checkpoint = None
        try:
            lab.reset()
            lab.pick_context = ("none", None)
        finally:
            lab.on_step, lab.on_checkpoint = on_step, checkpoint
        self.camera_frames.clear()
        self.scene_revision += 1
        return {"scene_revision": self.scene_revision}

    def move_cube(self, args):
        lab = self.lab
        color = args.get("color")
        if not isinstance(color, str) or color not in lab.cubes:
            raise PickFailure("unknown_color", "Choose red, green or blue")
        if lab.held_cube() is not None or getattr(lab, "pick_context", ("none", None))[0] != "none":
            raise PickFailure("gripper_loaded", "Finish or reset the current grasp first")
        xy = np.asarray(args.get("xy"), dtype=float)
        bench = lab.m.geom("workbench")
        half = lab.cfg["cube_edge_m"] / 2
        if (xy.shape != (2,) or not np.all(np.isfinite(xy))
                or np.any(np.abs(xy - bench.pos[:2]) > bench.size[:2] - half)):
            raise PickFailure("invalid_position", "Place the cube fully on the workbench")
        joint = lab.m.joint(f"{color}_joint")
        q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
        position = [*xy, lab.cfg["surface_z"] + half + .001, 1., 0., 0., 0.]
        scratch = lab.plan_data
        mj.mj_copyData(scratch, lab.m, lab.d)
        scratch.qpos[q:q + 7] = position
        mj.mj_fwdPosition(lab.m, scratch)
        cube = lab.cubes[color]
        for contact in scratch.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if cube in pair and pair - {cube, bench.id}:
                raise PickFailure("occupied_position", "Cube would intersect an object or the robot")
        self.set_state("EXECUTING")
        lab.d.qpos[q:q + 7] = position
        lab.d.qvel[v:v + 6] = 0.
        lab.d.qacc_warmstart[v:v + 6] = 0.
        mj.mj_forward(lab.m, lab.d)
        self.camera_frames.clear()
        self.scene_revision += 1
        lab.settle(.25)
        return {"scene_revision": self.scene_revision, "xyz_m": lab.xyz(color).tolist()}

    def run_pending(self):
        task, self.pending = self.pending, None
        self.active = task
        self.abort = None
        previous_state = self.state
        self.set_state("PLANNING")
        try:
            self.check_abort()
            data = self.execute(task)
            self.check_abort()
            detail = f"{data['placement_error_m'] * 1000:.1f} mm" if "placement_error_m" in data else ""
            result = self.reply(task, True, detail=detail, **data)
        except (PickFailure, MotionInterrupted) as exc:
            if exc.reason in FAULTS or isinstance(exc, MotionInterrupted) or self.state == "EXECUTING":
                self.lab.hold()
            result = self.reply(task, False, exc.reason, str(exc))
        except (ValueError, TypeError, OverflowError) as exc:
            self.lab.hold()
            result = self.reply(task, False, "invalid_request", str(exc))
        except Exception as exc:
            self.lab.hold()
            self.node.get_logger().error(f"Unexpected {task['op']} failure: {exc!r}")
            result = self.reply(task, False, "internal_error", str(exc))
        self.last_result = result
        self.pick_result(task, result)
        self.active = None
        self.abort = None
        if result["reason"] in FAULTS or (previous_state == "ERROR" and not result["success"]):
            state = "ERROR"
        elif (result["reason"] in {"stopped", "cancelled", "timeout"}
              or (previous_state == "STOPPED" and not result["success"])):
            state = "STOPPED"
        else:
            state = "IDLE"
        self.set_state(state)
        if self.observer is not None:
            self.observer.latest_result = (f"{task['op']}: {result['detail'] or 'OK'}" if result["success"]
                                           else f"{task['op']}: {result['reason']}")
