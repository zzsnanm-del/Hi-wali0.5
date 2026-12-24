"""NERO 七自由度机械臂 GraspGen-X 6-DoF 抓取候选离线碰撞过滤与 IK 排序模块。

过滤流水线（STAGES）：
  1. 桌面碰撞检查（table_collision）与 4 mm 体素化场景点云凸包碰撞检测（Hull.hits）；
  2. 基于 NERO STEP 夹爪 CAD 模型验证张开宽度与扫掠体积几何可行性（jaw_geometry）；
  3. 依据官方法兰→夹爪外参（T_sdk_flange_from_ggx_root）与 SDK 关节限位，
     在无驱动 MuJoCo 运动学模型中依次求解预抓取/抓取/逼近路径 IK（pregrasp / grasp / approach_ik）；
  4. 执行整臂自碰撞/环境碰撞复核（robot_collision），输出按关节代价排序的可执行候选。
"""
import importlib.util
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
import trimesh

ROOT = Path(__file__).resolve().parent.parent
SCENE_VOXEL_M = .004
TABLE_BAND_M = .004
TABLE_MARGIN_M = .003
SCENE_MARGIN_M = .004
CONTACT_PAD_M = .004
STEP_M = .006
MAX_JOINT_STEP_RAD = .18
MIN_SIGMA = .010
POSITION_TOL_M = .001
ANGLE_TOL_RAD = .015
ROT_SCALE = .28
STAGES = ("scene_unavailable", "table_collision", "scene_collision", "jaw_geometry",
          "pregrasp_ik", "grasp_ik", "approach_ik", "robot_collision", "passed")


def xml_add(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {key: str(value) for key, value in attrs.items()})


def vector(values):
    return " ".join(map(str, values))


def sdk_limits():
    path = ROOT / "pyAgxArm/pyAgxArm/api/constants.py"
    spec = importlib.util.spec_from_file_location("agx_constants", path)
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    return np.array(list(constants.ROBOT_JOINT_LIMIT_PRESET_RAD["nero"].values())).T


class Hull:
    """Convex CAD component, in the mesh's original coordinate frame."""
    def __init__(self, vertices):
        hull = ConvexHull(vertices)
        self.vertices = vertices[hull.vertices]
        self.aabb = np.array([self.vertices.min(axis=0), self.vertices.max(axis=0)])
        self.center = self.aabb.mean(axis=0)
        self.radius = np.linalg.norm(self.vertices - self.center, axis=1).max()
        self.faces = np.unique(hull.equations.round(8), axis=0)

    def hits(self, tree, rotation, origin, margin):
        center = origin + rotation @ self.center
        indices = tree.query_ball_point(center, self.radius + 2 * margin)
        if not indices:
            return False
        local = (tree.data[indices] - origin) @ rotation
        local = local[np.all((local >= self.aabb[0] - margin) & (local <= self.aabb[1] + margin), axis=1)]
        return bool(len(local) and (local @ self.faces[:, :3].T + self.faces[:, 3] <= margin).all(axis=1).any())


def voxel_points(points):
    _, idx = np.unique(np.floor(points / SCENE_VOXEL_M).astype(np.int32), axis=0, return_index=True)
    return points[idx]


class NeroFilter:
    def __init__(self, graspgen_root):
        asset = graspgen_root / "assets/x_grippers/nero_step"
        cfg = json.loads((asset / "config.json").read_text())
        self.pad = np.array(cfg["sweep_volume"]["offset"])
        self.pad_half = np.array(cfg["sweep_volume"]["extents"]) / 2
        urdf = ET.parse(asset / "gripper.urdf").getroot()
        self.max_open = sum(float(j.find("limit").get("upper")) for j in urdf.findall("joint"))
        t = json.loads((graspgen_root / "nero_adapter/validation.json").read_text())
        self.flange_from_gripper = np.array(t["T_sdk_flange_from_ggx_root"])
        self.gripper_from_flange = np.linalg.inv(self.flange_from_gripper)
        self.fingers = []
        self.parts = []

        source = ROOT / "nero/nero.xml"
        model = ET.parse(source).getroot()
        model.find("compiler").set("meshdir", str(source.parent / "assets"))
        wrist = model.find(".//body[@name='link7']")
        for node in list(wrist.findall("body")) + [g for g in wrist.findall("geom") if g.get("mesh") != "link7"]:
            wrist.remove(node)
        for tag in ("actuator", "equality", "keyframe"):
            model.remove(model.find(tag))
        contact = model.find("contact")
        xml_add(contact, "exclude", body1="link5", body2="link7")  # Same as nero_pick_lab.
        rotation = self.flange_from_gripper[:3, :3]
        quat = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
        mount = xml_add(wrist, "body", name="step_gripper", pos=vector(self.flange_from_gripper[:3, 3]),
                        quat=vector(quat))
        for i, (name, sign) in enumerate((("gripper_base", 0), ("left_finger", -1), ("right_finger", 1))):
            mesh = trimesh.load_mesh(asset / "meshes" / f"{name}.obj")
            body = mount
            if sign:
                body = xml_add(mount, "body", name=name)
                xml_add(body, "joint", name=name, type="slide", axis=f"{sign} 0 0", limited="false")
                self.fingers.append(name)
            for j, component in enumerate(mesh.split(only_watertight=False, repair=False)):
                hull = Hull(component.vertices)
                self.parts.append((hull, sign))
                # MuJoCo uses convex collision meshes. Preserve each CAD part separately.
                part = f"step_{i}_{j}"
                xml_add(model.find("asset"), "mesh", name=part, vertex=vector(hull.vertices.ravel()))
                xml_add(body, "geom", name=part, type="mesh", mesh=part, group=3, density=300)
        for body in ["link6", "link7"]:
            for gripper in ("step_gripper", *self.fingers):
                xml_add(contact, "exclude", body1=body, body2=gripper)
        for finger in self.fingers:
            xml_add(contact, "exclude", body1="step_gripper", body2=finger)

        self.m = mj.MjModel.from_xml_string(ET.tostring(model, encoding="unicode"))
        self.d = mj.MjData(self.m)
        self.wrist = self.m.body("link7").id
        self.qids = np.array([self.m.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
        self.vids = np.array([self.m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self.jaws = [self.m.joint(name).qposadr[0] for name in self.fingers]
        self.limits = sdk_limits()
        self.jp, self.jr = np.zeros((2, 3, self.m.nv))
        self.arm = [(self.m.body(name).id, Hull(trimesh.load_mesh(source.parent / "assets" / f"{name}.obj").vertices))
                    for name in ["base_link", *(f"link{i}" for i in range(1, 8))]]

    def place(self, q, opening):
        self.d.qpos[self.qids] = q
        self.d.qpos[self.jaws] = opening / 2
        mj.mj_kinematics(self.m, self.d)

    def flange(self):
        return self.d.xpos[self.wrist], self.d.xmat[self.wrist].reshape(3, 3)

    def safe_bounds(self):
        low = self.limits[0] + 0.06
        high = self.limits[1] - 0.06
        low[1] = max(low[1], 0.0)
        low[2], high[2] = max(low[2], -np.deg2rad(95.0)), min(high[2], np.deg2rad(95.0))
        low[4], high[4] = max(low[4], -np.deg2rad(130.0)), min(high[4], np.deg2rad(130.0))
        return np.vstack([low, high])

    def solve(self, pose, seed, opening, attempts=45, bounds=None):
        goal_xyz, goal_r = pose[:3, 3], pose[:3, :3]

        def error(q):
            self.place(q, opening)
            p, r = self.flange()
            return np.r_[p - goal_xyz, (r - goal_r).ravel() * (ROT_SCALE / np.sqrt(2))]

        def jac(q):
            self.place(q, opening)
            mj.mj_comPos(self.m, self.d)
            mj.mj_jacBody(self.m, self.d, self.jp, self.jr, self.wrist)
            angular = self.jr[:, self.vids].T[:, None, :]
            derivatives = np.cross(angular, self.flange()[1].T).transpose(2, 1, 0).reshape(9, 7)
            return np.vstack([self.jp[:, self.vids], derivatives * (ROT_SCALE / np.sqrt(2))])

        if bounds is None:
            bounds = self.safe_bounds()
        fit = least_squares(error, np.clip(seed, *bounds), jac=jac, bounds=bounds,
                            max_nfev=attempts, gtol=1e-5, ftol=1e-5, xtol=1e-5)
        if self.tracks(fit.x, opening, pose):
            jac(fit.x)
            sigma = np.linalg.svd(np.vstack([self.jp[:, self.vids], ROT_SCALE*self.jr[:, self.vids]]),
                                  compute_uv=False)[-1]
            if sigma >= MIN_SIGMA:
                return fit.x
        return None

    def tracks(self, q, opening, pose):
        self.place(q, opening)
        p, r = self.flange()
        return (np.linalg.norm(p - pose[:3, 3]) <= POSITION_TOL_M
                and Rotation.from_matrix(r.T @ pose[:3, :3]).magnitude() <= ANGLE_TOL_RAD)

    def robot_hit(self, q, opening, plane, scene, all_points, target_in_jaws=False, target_margin_m=.001):
        self.place(q, opening)
        for link, (body, hull) in enumerate(self.arm):
            r = self.d.xmat[body].reshape(3, 3)
            xyz = self.d.xpos[body]
            if link and np.min(hull.vertices @ (r.T @ plane[:3])) + xyz @ plane[:3] + plane[3] < TABLE_MARGIN_M:
                return "arm_table"
            if link and hull.hits(all_points, r, xyz, SCENE_MARGIN_M):
                return "arm_scene"
        mj.mj_fwdPosition(self.m, self.d)
        if any(contact.dist < -0.001 for contact in self.d.contact):
            return "self_collision"
        # Check STEP collision using the actually reached FK, including IK residual.
        p, r = self.flange()
        gripper_r = r @ self.flange_from_gripper[:3, :3]
        gripper_p = p + r @ self.flange_from_gripper[:3, 3]
        for hull, sign in self.parts:
            origin = gripper_p + gripper_r[:, 0] * (sign * opening / 2)
            if np.min(hull.vertices @ (gripper_r.T @ plane[:3])) + origin @ plane[:3] + plane[3] < TABLE_MARGIN_M:
                return "gripper_table"
            if hull.hits(scene, gripper_r, origin, SCENE_MARGIN_M):
                return "gripper_scene"
            if (not target_in_jaws or sign == 0) and hull.hits(all_points, gripper_r, origin, target_margin_m):
                return "gripper_target"
        return None

    def jaw(self, target, r, xyz, margin):
        local = (target - xyz) @ r
        # Estimate the necessary centered aperture at the contact band, including asymmetry.
        in_band = (np.abs(local[:, 1:] - self.pad[1:]) <= self.pad_half[1:] + CONTACT_PAD_M).all(axis=1)
        near = local[in_band & (np.abs(local[:, 0]) <= self.max_open / 2 + 0.040), 0]
        if len(near) < 6:
            return None
        lower, upper = np.quantile(near, [.02, .98])
        width = 2 * max(abs(lower), abs(upper))
        return width, width + margin, len(near)

    def check_tool(self, pose, plane, scene, all_points, opening, closing, sweeps):
        r, p = pose[:3, :3], pose[:3, 3]
        table_hit = False
        scene_hit = None
        for hull, sign, sweep in sweeps:
            opened = p + r[:, 0] * (sign * opening / 2)
            closed = p + r[:, 0] * (sign * closing / 2)
            normal = r.T @ plane[:3]
            clearance = min(np.min(sweep.vertices @ normal) + opened @ plane[:3],
                            np.min(hull.vertices @ normal) + closed @ plane[:3])
            table_hit |= clearance + plane[3] < TABLE_MARGIN_M
            if scene_hit is not None:
                continue
            # Test the solid, including points inside it. Target points in the open gap are allowed.
            if sweep.hits(scene, r, opened, SCENE_MARGIN_M):
                scene_hit = "gripper_approach_scene"
            elif sweep.hits(all_points, r, opened, .001):
                scene_hit = "gripper_approach_target_or_scene"
            elif sign and closing != opening:
                closure = Hull(np.vstack([hull.vertices, hull.vertices + [sign * (opening-closing) / 2, 0, 0]]))
                if closure.hits(scene, r, closed, SCENE_MARGIN_M):
                    scene_hit = "gripper_closure_scene"
        return bool(table_hit), scene_hit

    def check_ik(self, pre, grasp, opening, closing, plane, scene, all_points, reference, steps):
        safe = self.safe_bounds()
        low, high = safe[0], safe[1]
        rng = np.random.default_rng(936)
        az = np.arctan2(pre[1, 3], pre[0, 3])
        ref = np.clip(reference, low, high)
        local_bounds = np.vstack([np.maximum(low, ref - np.deg2rad(95.0)), np.minimum(high, ref + np.deg2rad(95.0))])
        local_seeds = [(ref, local_bounds), *[(np.clip(ref + rng.normal(0.0, 0.30, 7), *local_bounds), local_bounds) for _ in range(4)]]
        broad_raw = [(low + high) / 2, *rng.uniform(low, high, size=(8, 7))]
        for seed in broad_raw[1:6]:
            seed[0] = np.clip(az + (seed[0] * .18), low[0], high[0])
        seed_plan = [*local_seeds, *[(s, safe) for s in broad_raw]]
        paths = []
        furthest = 0
        robot_reason = None
        solutions = []
        waypoints = [pre + a * (grasp-pre) for a in np.linspace(0, 1, steps+1)]
        for seed, sb in seed_plan:
            if paths and sb is safe and np.max(np.abs(paths[0][1][0] - reference)) <= np.deg2rad(95.0):
                break
            start = self.solve(pre, seed, opening, bounds=sb)
            if start is None or any(np.linalg.norm(start - q) < .12 for q in solutions):
                continue
            solutions.append(start)
            furthest = max(furthest, 1)
            goal = self.solve(grasp, start, opening)
            if goal is not None:
                furthest = max(furthest, 2)
            poses = [start]
            for target in waypoints[1:]:
                q = self.solve(target, poses[-1], opening, attempts=20)
                if q is None or np.max(np.abs(q - poses[-1])) > MAX_JOINT_STEP_RAD:
                    break
                poses.append(q)
            if len(poses) != len(waypoints):
                continue
            furthest = 3
            # Test the solved samples and the midpoints of the joint interpolation.
            # The latter must also stay on the intended Cartesian approach.
            nodes = [(poses[0], pre)]
            for a, b, qa, qb in zip(waypoints[:-1], waypoints[1:], poses[:-1], poses[1:]):
                nodes.extend([((qa+qb)/2, (a+b)/2), (qb, b)])
            if not all(self.tracks(q, opening, target) for q, target in nodes):
                continue
            if problem := next((p for q, _ in nodes if (p := self.robot_hit(q, opening, plane, scene, all_points))), None):
                robot_reason = problem
                continue
            closed_hit = self.robot_hit(poses[-1], closing, plane, scene, all_points, target_in_jaws=True)
            if closed_hit:
                robot_reason = closed_hit
                continue
            path = np.asarray(poses)
            cost = float(np.linalg.norm(path[0] - reference) + 1.2 * np.max(np.abs(path[0] - reference)) + np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            paths.append((cost, path))
            if len(paths) == 4:
                break
        if paths:
            return min(paths, key=lambda x: x[0]), None
        if robot_reason:
            return None, ("robot_collision", robot_reason)
        if furthest == 1:
            # An endpoint can be reachable on a branch that cannot continue from this pregrasp.
            for seed, _ in seed_plan:
                if self.solve(grasp, seed, opening) is not None:
                    furthest = 2
                    break
        stages = ("pregrasp_ik", "grasp_ik", "approach_ik", "approach_ik")
        return None, (stages[furthest], None)

    def filter(self, request):
        started = perf_counter()
        settings = request["settings"]
        reference = np.asarray(settings["reference_q_rad"])
        if np.any(reference < self.limits[0]) or np.any(reference > self.limits[1]):
            raise ValueError("离线参考关节角超出 NERO SDK 限位")
        plane, paths = request["plane"], []
        target = np.asarray(request["target"]).reshape(-1, 3)
        outside = np.asarray(request["scene"]).reshape(-1, 3)
        counts = dict.fromkeys(STAGES, 0)
        rows = request["candidates"]
        scene_ok = plane is not None and len(outside) >= 40
        if scene_ok:
            plane = np.asarray(plane)
            # Remove the measured support surface only; an infinite analytic plane checks it.
            outside = voxel_points(outside[np.abs(outside @ plane[:3] + plane[3]) > TABLE_BAND_M])
            scene = cKDTree(outside)
            all_points = cKDTree(np.vstack([outside, voxel_points(target)]))
        approach = settings["approach_mm"] / 1000
        sweeps = [(hull, sign, Hull(np.vstack([hull.vertices, hull.vertices - [0, 0, approach]])))
                  for hull, sign in self.parts] if scene_ok else []
        for row in rows:
            stage, detail = "scene_unavailable", None
            if scene_ok:
                grasp_root = np.asarray(row["T_base_from_ggx_root"])
                grasp = grasp_root @ self.gripper_from_flange
                pre = grasp.copy()
                r, p = grasp_root[:3, :3], grasp_root[:3, 3]
                pre[:3, 3] -= approach * r[:, 2]
                row["T_base_from_sdk_flange"] = grasp.tolist()
                row["T_base_from_sdk_flange_pregrasp"] = pre.tolist()
                jaw = self.jaw(target, r, p, settings["margin_mm"] / 1000)
                width, opening, points = jaw or (self.max_open, self.max_open, 0)
                checked_open = min(opening, self.max_open)
                table_hit, scene_hit = self.check_tool(grasp_root, plane, scene, all_points,
                                                        checked_open, min(width, checked_open), sweeps)
                row.update(tool_table_collision=table_hit, tool_scene_collision=scene_hit)
                if table_hit:
                    stage, detail = "table_collision", "step_gripper"
                elif scene_hit is not None:
                    stage, detail = "scene_collision", scene_hit
                elif jaw is None or opening > self.max_open:
                    stage, detail = "jaw_geometry", "no_contact_band_points" if jaw is None else "over_max_opening"
                else:
                    result, failure = self.check_ik(pre, grasp, opening, width, plane, scene, all_points, reference,
                                                    ceil(approach / STEP_M))
                    if failure is not None:
                        stage, detail = failure
                    else:
                        stage = "passed"
                        cost, q = result
                        row.update(motion_cost_rad=cost, ranking_score=row["score"] - settings["motion_weight"] * cost,
                                   opening_mm=opening*1000, observed_contact_width_mm=width*1000,
                                   jaw_band_points=points, approach_q_rad=q.tolist(),
                                   pregrasp_q_rad=q[0].tolist(), grasp_q_rad=q[-1].tolist())
                        paths.append(row)
            row.update(filter_stage=stage, filter_detail=detail)
            counts[stage] += 1
        paths.sort(key=lambda c: (-c["ranking_score"], c["rank"]))
        for i, row in enumerate(paths, start=1):
            row["filtered_rank"] = i
        return {"candidates": rows, "stage_counts": counts, "seconds": perf_counter() - started,
                "scene_points": len(outside), "settings": settings}


def main(graspgen_root):
    check = NeroFilter(graspgen_root)
    for line in sys.stdin:
        try:
            response = check.filter(json.loads(line))
        except (ValueError, RuntimeError) as exc:
            response = {"error": str(exc)}
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
