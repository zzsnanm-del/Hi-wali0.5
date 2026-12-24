"""Standalone NERO tabletop lab. Core controller is independent of ROS and vision."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
CAMERA = "camera_optical"
FRAME = "world"


class PickFailure(RuntimeError):
    def __init__(self, reason, detail):
        self.reason = reason
        super().__init__(detail)


def child(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def vec(values):
    return " ".join(str(value) for value in values)


def asset_path(path):
    if path:
        return Path(path).expanduser().resolve(strict=True)
    choices = [
        ROOT.parent / "nero" / "nero.xml",
        ROOT.parent.parent / "work/agx-nero-upstream/mujoco/agilex_arm/agilex_nero/nero.xml",
    ]
    for choice in choices:
        if choice.is_file():
            return choice.resolve()
    raise FileNotFoundError("Use --model to locate the standalone NERO nero.xml")


def make_model(path, cfg):
    robot = ET.parse(path).getroot()
    robot.find("compiler").set("meshdir", str(path.parent / "assets"))
    lab = ET.parse(ROOT / "scene.xml").getroot()
    wrist = robot.find(".//body[@name='link7']")
    scene_world = lab.find("worldbody")
    camera_mount = scene_world.find("frame[@name='wrist_camera_mount']")
    scene_world.remove(camera_mount)
    wrist.append(camera_mount)
    for tag in ("worldbody", "asset"):
        robot.find(tag).extend(lab.find(tag))
    robot.extend([lab.find("visual"), lab.find("statistic")])
    robot.find("option").set("timestep", ".002")
    robot.find("option").set("iterations", "65")
    for joint in robot.findall("default//joint"):
        joint.set("damping", ".35")
        joint.set("frictionloss", ".04")
    for actuator in robot.findall("actuator/position"):
        if actuator.get("name") == "gripper":
            actuator.set("kp", "650")
            actuator.set("kv", "8")
        else:
            actuator.set("kp", "260")
            actuator.set("kv", "14")
    child(robot.find("contact"), "exclude", body1="link5", body2="link7")
    robot.find(".//body[@name='base_link']").set("quat", "0 0 0 1")
    child(wrist, "site", name="tcp", pos=".157 0 -.0235", size=".003", rgba="0 0 0 0")
    for side in (1, 2):
        finger = robot.find(f".//body[@name='gripper_link{side}']")
        for geom in finger.findall("geom"):
            if geom.get("contype") != "0":
                geom.set("friction", "1.8 .025 .002")
                geom.set("solref", ".006 1")
                geom.set("rgba", "0 0 0 0")
                geom.set("name", f"finger{side}")
    half = cfg["cube_edge_m"] / 2
    z = cfg["surface_z"] + half
    world = robot.find("worldbody")
    for color, target in cfg["targets"].items():
        x, y = target["drop_xy"]
        rgb = target["color"]
        child(world, "geom", name=f"zone_{color}", type="box", pos=vec([x,y,cfg["surface_z"]+.0003]),
              size=".049 .049 .0003", rgba=vec([*rgb,.42]), contype="0", conaffinity="0")
        b = child(world, "body", name=color, pos=vec([*target["pick_xy"], z+.001]))
        child(b, "freejoint", name=f"{color}_joint")
        child(b, "geom", name=f"cube_{color}", type="box", size=vec([half]*3), mass=cfg["cube_mass_kg"],
              rgba=vec([*rgb,1]), friction="1.5 .024 .0015", solref=".006 1")
    return mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))


def down_rotation(yaw, tilt=-.27):
    z = np.array([np.sin(yaw), -np.cos(yaw), 0.])
    x = np.array([0., 0., -1.])
    y = np.cross(z, x)
    return np.column_stack([np.cos(tilt)*x + np.sin(tilt)*y,
                            -np.sin(tilt)*x + np.cos(tilt)*y,z])


def rot_error(goal, measured):
    q = np.empty(4)
    result = np.empty(3)
    mj.mju_mat2Quat(q, np.ascontiguousarray((goal @ measured.T).ravel()))
    mj.mju_quat2Vel(result, q if q[0] >= 0 else -q, 1.)
    return result


class Lab:
    def __init__(self, config, model):
        self.cfg = config
        self.m = make_model(model, config)
        self.d = mj.MjData(self.m)
        self.plan_data = mj.MjData(self.m)
        self.arm = [self.m.joint(f"joint{i}") for i in range(1,8)]
        self.q = np.array([j.qposadr[0] for j in self.arm])
        self.v = np.array([j.dofadr[0] for j in self.arm])
        self.a = [self.m.actuator(j.name).id for j in self.arm]
        self.bounds = np.array([j.range.copy() for j in self.arm])
        self.grip = self.m.actuator("gripper").id
        self.fingers = {self.m.geom(f"finger{i}").id for i in (1,2)}
        self.tcp = self.m.site("tcp").id
        self.camera = self.m.camera(CAMERA).id
        self.robot = self.m.body("base_link").id
        self.cubes = {k:self.m.geom(f"cube_{k}").id for k in self.cfg["targets"]}
        self.obstacle = self.m.geom("obstacle").id
        self.home = np.array(config["home_rad"])
        self.jp = np.zeros((3,self.m.nv))
        self.jr = np.zeros_like(self.jp)
        self.on_step = None
        self.on_checkpoint = None
        self.on_phase = None
        self.reset()

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[self.q] = self.home
        for i, sign in ((1,1),(2,-1)):
            self.d.qpos[self.m.joint(f"gripper_joint{i}").qposadr[0]] = sign*.036
        self.target = self.home.copy()
        self.d.ctrl[self.grip] = .036
        mj.mj_forward(self.m,self.d)
        self.settle(.24)

    def xyz(self,color):
        return self.d.geom_xpos[self.cubes[color]].copy()

    def camera_pose(self):
        """Snapshot the position and orientation of the ROS optical frame in world."""
        position = self.d.cam_xpos[self.camera].copy()
        # MuJoCo looks along -Z with +Y up. ROS optical uses +Z forward and +Y down.
        rotation = self.d.cam_xmat[self.camera].reshape(3, 3) * [1., -1., -1.]
        return position, rotation

    def world_point(self, frame, point, *, camera_pose=None):
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise PickFailure("location_error", "Expected finite XYZ in meters")
        if frame == FRAME:
            return point
        if frame != CAMERA:
            raise PickFailure("frame_error", f"Unsupported frame {frame!r}")
        position, rotation = self.camera_pose() if camera_pose is None else camera_pose
        return position + rotation @ point

    def camera_point(self, xyz):
        position, rotation = self.camera_pose()
        return rotation.T @ (xyz - position)

    def bad_contact(self, data, permitted=None, carrying=False):
        for con in data.contact:
            a,b = con.geom
            ids={a,b}
            penetration_limit = 0. if self.obstacle in ids else -.00035
            if con.dist > penetration_limit:
                continue
            arm = any(self.m.body_rootid[self.m.geom_bodyid[i]]==self.robot for i in ids)
            if arm and permitted in ids and ids & self.fingers:
                continue
            if arm or (carrying and permitted in ids and self.obstacle in ids):
                return " / ".join(self.m.geom(i).name or self.m.body(self.m.geom_bodyid[i]).name for i in (a,b))
        return None

    def checkpoint(self):
        if self.on_checkpoint:
            self.on_checkpoint()

    def phase(self, value):
        if self.on_phase:
            self.on_phase(value)

    def advance(self, q):
        self.d.ctrl[self.a] = q + self.d.qfrc_bias[self.v]/260.
        mj.mj_step(self.m, self.d)

    def hold(self):
        # Keep the current gripper command, including when holding a payload.
        self.target = np.clip(self.d.qpos[self.q], self.bounds[:, 0], self.bounds[:, 1])
        self.d.ctrl[self.a] = self.target + self.d.qfrc_bias[self.v]/260.

    def step(self, q, permitted=None, carrying=False):
        self.checkpoint()
        self.advance(q)
        if pair := self.bad_contact(self.d, permitted, carrying):
            raise PickFailure("collision", pair)
        if self.on_step:
            self.on_step(self)

    def settle(self, seconds, permitted=None, carrying=False):
        for _ in range(round(seconds/self.m.opt.timestep)):
            self.step(self.target, permitted, carrying)
        mj.mj_forward(self.m,self.d)

    def jacobian(self, data):
        mj.mj_jacSite(self.m,data,self.jp,self.jr,self.tcp)
        return np.vstack([self.jp[:,self.v], .28*self.jr[:,self.v]])

    def ik(self, point, rotation, seed):
        q = seed.copy()
        t = self.plan_data
        for _ in range(245):
            self.checkpoint()
            t.qpos[self.q] = q
            mj.mj_fwdPosition(self.m,t)
            dx = point-t.site_xpos[self.tcp]
            dr = rot_error(rotation,t.site_xmat[self.tcp].reshape(3,3))
            j = self.jacobian(t)
            smallest = np.linalg.svd(j,compute_uv=False)[-1]
            if np.linalg.norm(dx)<.0011 and np.linalg.norm(dr)<.022:
                if smallest < self.cfg["min_jacobian_sigma"]:
                    raise PickFailure("singularity", f"Jacobian sigma={smallest:.4f}")
                return q
            damping = .005 + max(0., .04-smallest)*.55
            delta = j.T @ np.linalg.solve(j@j.T + np.eye(6)*damping**2, np.r_[dx,.28*dr])
            q = np.clip(q+np.clip(delta,-.14,.14),self.bounds[:,0]+.003,self.bounds[:,1]-.003)
        raise PickFailure("planning_failed", f"IK at {np.round(point,3)}")

    def check_path(self, previous, end, permitted, payload):
        t = self.plan_data
        n = max(3,int(np.max(np.abs(end-previous))/.045)+1)
        for alpha in np.linspace(0,1,n):
            self.checkpoint()
            t.qpos[self.q] = previous + alpha*(end-previous)
            mj.mj_fwdPosition(self.m,t)
            if payload is not None:
                free, offset, relative = payload
                r = t.site_xmat[self.tcp].reshape(3,3)
                t.qpos[free:free+3] = t.site_xpos[self.tcp] + r @ offset
                mj.mju_mat2Quat(t.qpos[free+3:free+7],np.ascontiguousarray((r@relative).ravel()))
                mj.mj_fwdPosition(self.m,t)
            if pair := self.bad_contact(t, permitted, payload is not None):
                raise PickFailure("planning_failed", f"path intersects {pair}")
            if alpha > 0 and np.linalg.svd(self.jacobian(t), compute_uv=False)[-1] < self.cfg["min_jacobian_sigma"]:
                raise PickFailure("singularity", "Jacobian limit along path")

    def prepare_path(self, permitted, carrying):
        self.plan_data.qpos[:] = self.d.qpos
        if not carrying:
            return None
        body = self.m.geom_bodyid[permitted]
        joint = self.m.body_jntadr[body]
        free = self.m.jnt_qposadr[joint]
        start = self.d.site_xpos[self.tcp]
        r = self.d.site_xmat[self.tcp].reshape(3, 3)
        return free, r.T @ (self.d.xpos[body] - start), r.T @ self.d.xmat[body].reshape(3, 3)

    def plan(self, point, rotation, *, straight=False, permitted=None, carrying=False):
        self.phase("PLANNING")
        actual = self.d.qpos[self.q].copy()
        start = self.d.site_xpos[self.tcp].copy()
        payload = self.prepare_path(permitted, carrying)
        if straight:
            factors = np.linspace(0,1,max(2,int(np.linalg.norm(point-start)/.018)+2))[1:]
            points = [start+f*(point-start) for f in factors]
        else:
            points=[point]
        q = actual
        result=[]
        for pos in points:
            if straight:
                planned=self.ik(pos,rotation,q)
                self.check_path(q,planned,permitted,payload)
            else:
                last=None
                rng=np.random.default_rng(42)
                candidates=[q,self.home,*[q+rng.normal(0,.42,7) for _ in range(11)]]
                for seed in candidates:
                    try:
                        planned=self.ik(pos,rotation,np.clip(seed,self.bounds[:,0]+.003,self.bounds[:,1]-.003))
                        self.check_path(q,planned,permitted,payload)
                        break
                    except PickFailure as error:
                        last=error
                else:
                    raise last
            result.append(planned)
            q=planned
        return result

    def follow_joint_path(self, start, waypoints, permitted=None, carrying=False):
        self.phase("EXECUTING")
        nodes=np.vstack([start,*waypoints])
        spans=np.maximum(np.max(np.abs(np.diff(nodes,axis=0)),axis=1),.0001)
        phases=np.r_[0.,np.cumsum(spans)/spans.sum()]
        duration=max(.24,float(spans.sum())/.85)*1.45
        for i in range(1,round(duration/self.m.opt.timestep)+1):
            a=min(1.,i*self.m.opt.timestep/duration)
            a=a*a*(3-2*a)
            ctrl=[np.interp(a,phases,nodes[:,axis]) for axis in range(7)]
            self.step(np.array(ctrl),permitted,carrying)
        self.target=nodes[-1].copy()
        self.settle(.16,permitted,carrying)

    def move_joints(self, angles, *, permitted=None, carrying=False):
        goal = np.asarray(angles, dtype=float)
        if goal.shape != (7,) or not np.all(np.isfinite(goal)):
            raise PickFailure("invalid_joints", "Expected seven finite joint angles in radians")
        if np.any(goal < self.bounds[:, 0]) or np.any(goal > self.bounds[:, 1]):
            raise PickFailure("joint_limits", "Joint goal is outside the model limits")
        self.phase("PLANNING")
        start = self.d.qpos[self.q].copy()
        self.check_path(start, goal, permitted, self.prepare_path(permitted, carrying))
        self.follow_joint_path(start, [goal], permitted, carrying)
        error = float(np.max(np.abs(goal - self.d.qpos[self.q])))
        if error > .02:
            raise PickFailure("tracking_error", f"Joint tracking error {error:.4f} rad")
        return error

    def move(self, point, rotation, *, straight=False, permitted=None, carrying=False):
        supposed = self.plan(np.asarray(point),rotation,straight=straight,permitted=permitted,carrying=carrying)
        self.follow_joint_path(self.d.qpos[self.q].copy(), supposed, permitted, carrying)
        dx=float(np.linalg.norm(point-self.d.site_xpos[self.tcp]))
        dr=float(np.degrees(np.linalg.norm(rot_error(rotation,self.d.site_xmat[self.tcp].reshape(3,3)))))
        if dx>self.cfg["position_tolerance_m"] or dr>self.cfg["orientation_tolerance_deg"]:
            raise PickFailure("tracking_error",f"{dx*1000:.1f} mm, {dr:.1f} deg")
        return dx,dr

    def is_sorted(self, color):
        xyz = self.xyz(color)
        drop_xy = self.cfg["targets"][color]["drop_xy"]
        height = self.cfg["surface_z"] + self.cfg["cube_edge_m"] / 2
        return bool(np.linalg.norm(xyz[:2] - drop_xy) <= .022 and abs(xyz[2] - height) <= .006)

    def held_cube(self):
        for cube in self.cubes.values():
            contacts = {i for c in self.d.contact if cube in c.geom
                        for i in c.geom if i in self.fingers}
            if contacts == self.fingers:
                return cube
        return None

    def pick(self, color, frame, coordinates, *, camera_pose=None):
        if color not in self.cubes:
            raise PickFailure("location_error",f"Unknown color {color!r}")
        goal = self.world_point(frame, coordinates, camera_pose=camera_pose)
        actual=self.xyz(color)
        if np.linalg.norm(goal-actual)>self.cfg["detection_error_m"]:
            raise PickFailure("location_error","Detection is too far from the simulated target")
        drop_xy=np.array(self.cfg["targets"][color]["drop_xy"])
        if self.is_sorted(color):
            raise PickFailure("already_sorted",color)
        cube=self.cubes[color]
        self.d.ctrl[self.grip]=.036
        rz=down_rotation(self.cfg["targets"][color]["yaw_rad"])
        z=self.cfg["clearance_z_m"]
        above=np.array([goal[0],goal[1],z])
        self.move(above,rz)
        self.move(goal + [0.,0.,.006],rz,straight=True,permitted=cube)
        self.d.ctrl[self.grip]=.011
        self.settle(.40,cube)
        contacts={i for c in self.d.contact if cube in c.geom for i in c.geom if i in self.fingers}
        if contacts!=self.fingers:
            raise PickFailure("grasp_unstable","Both jaws must touch the cube")
        self.move(above,rz,straight=True,permitted=cube,carrying=True)
        if self.xyz(color)[2]-actual[2]<.07:
            raise PickFailure("grasp_unstable","Cube did not rise with the jaws")
        self.move([*drop_xy,z],rz,straight=True,permitted=cube,carrying=True)
        place=np.array([*drop_xy,self.cfg["surface_z"]+self.cfg["cube_edge_m"]/2+.011])
        self.move(place,rz,straight=True,permitted=cube,carrying=True)
        if np.linalg.norm(self.xyz(color)[:2]-drop_xy)>.023:
            raise PickFailure("grasp_unstable","Cube slipped before release")
        self.d.ctrl[self.grip]=.036
        self.settle(.28,cube)
        self.move([*drop_xy,z],rz,straight=True)
        err=float(np.linalg.norm(self.xyz(color)[:2]-drop_xy))
        if err>.022 or abs(self.xyz(color)[2]-(self.cfg["surface_z"]+self.cfg["cube_edge_m"]/2))>.006:
            raise PickFailure("placement_error",f"Cube center error {err*1000:.1f} mm")
        return err


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--config",type=Path,default=ROOT/"config.json")
    parser.add_argument("--mode",choices=("validate","viewer","ros","demo"),default="viewer")
    parser.add_argument("--camera", choices=(CAMERA, "overview"), default=CAMERA,
                        help="Camera selected when opening the viewer")
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    lab=Lab(json.loads(args.config.read_text()),asset_path(args.model))
    if args.mode=="viewer":
        import mujoco.viewer
        with mujoco.viewer.launch_passive(lab.m,lab.d) as view:
            camera = lab.m.camera(args.camera).id
            view.cam.type=mj.mjtCamera.mjCAMERA_FIXED
            view.cam.fixedcamid=camera
            while view.is_running():
                view.sync()
                time.sleep(.03)
    elif args.mode=="ros":
        from ros_interface import run
        run(lab,args.output)
    else:
        from validation import run
        run(lab,args.mode,args.output)


if __name__=="__main__":
    # ROS and validation import PickFailure from this module.
    sys.modules["grasp_node"] = sys.modules[__name__]
    main()
