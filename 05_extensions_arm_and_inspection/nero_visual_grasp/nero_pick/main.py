#!/usr/bin/env python3
"""NERO 指哪抓哪主程序：RGB-D + MobileSAM 点选分割 + PCA/OBB 对照 + GraspGen-X + NERO Filter + 姿态挑选 + 真机抓放。"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from datetime import datetime
import json, os, signal, socket, struct, subprocess, sys, termios, threading, time, tty
from pathlib import Path
from queue import Empty, Queue
from select import select
from shutil import which

import numpy as np

# ---------------------------- 路径与参数 ----------------------------

ROOT = Path(__file__).resolve().parent
ROBOT_WORKSPACE = ROOT.parent
YOLO_DIR, VISION_DIR, GRASPGEN_ROOT = ROBOT_WORKSPACE / "yolo26", ROBOT_WORKSPACE / "nero_vision", ROBOT_WORKSPACE / "GraspGenX"
SAM_CANDIDATES = (ROOT / "sam2.1_s.pt", ROBOT_WORKSPACE / "sam2.1_s.pt", ROOT / "sam2.1_b.pt", ROBOT_WORKSPACE / "sam2.1_b.pt", ROOT / "mobile_sam.pt")
DROP_JSON, RESULTS_DIR = ROOT / "drop_pose.json", ROOT / "results"
CALIB_CANDIDATES = (
    VISION_DIR / "handeye_calibration_20261211_joint_bundle.json",
    Path(str(Path.home() / 'nero_vla/sim_r2s2r/reports/handeye_calibration_20261211_joint_bundle.json')),
)
NERO_ENV_PYTHON = str(Path.home() / 'nero_vla/environments/nero_env/bin/python')
FONTS = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")

APPROACH_MM, LIFT_MM, MARGIN_MM, MOTION_WEIGHT = 60.0, 80.0, 6.0, 0.25
SDK_LIMITS_RAD = np.deg2rad([
    [-155.0, 155.0], [-100.0, 100.0], [-158.0, 158.0], [-58.0, 123.0],
    [-158.0, 158.0], [-42.0, 50.0], [-90.0, 90.0],
]).T
JOINT_MARGIN_RAD = np.deg2rad(3.4)
MAX_JUMP_RAD = np.deg2rad(95.0)
SPEED, CLOSE_MM, FORCE_N, TIMEOUT_S, EXTRA_OPEN_MM = 5, 0.0, 1.0, 60.0, 10.0
SCENE_STEP, FRAME_TIMEOUT = 3, 8.0

WINDOW_RGB = "NERO Pick - RGB"
FRAME_HEADER = struct.Struct("!2I")
FILTER_MODES = ("全部", "顶抓", "侧抓", "斜抓")
RANK_COLORS = ("#0072b2", "#119e79", "#bb6800", "#bb5893", "#b53731")
NEIGHBORS = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
STAGE_LABELS = {
    "scene_unavailable": "场景不足", "table_collision": "桌面碰撞", "scene_collision": "场景碰撞",
    "jaw_geometry": "开口超限", "pregrasp_ik": "预抓取IK", "grasp_ik": "抓取IK",
    "approach_ik": "接近IK", "robot_collision": "整臂碰撞", "passed": "通过",
}
_FONTS = {}


# ---------------------------- 标定、位姿与投放点 ----------------------------

def load_calibration(path=None):
    src = Path(path) if path else next((p for p in CALIB_CANDIDATES if p.is_file()), None)
    if src is None or not src.is_file():
        raise FileNotFoundError("未找到 2026-12-11 联合标定 JSON")
    data = json.loads(src.read_text(encoding="utf-8"))
    T = np.asarray(data["final_refit_all_55_poses"]["T_base_ext"], dtype=np.float64)
    ext = data["intrinsics_verified"]["external"]
    if T.shape != (4, 4) or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError(f"外参矩阵无效：{src}")
    return {"path": str(src), "T": T, "K": np.asarray(ext["K"], float),
            "dist": np.asarray(ext["dist"], float), "wh": tuple(int(v) for v in ext["wh"])}


def load_drop(path):
    if not path.is_file():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        q = [float(v) for v in d["joint_q_rad"]] if d.get("joint_q_rad") is not None else None
        if q is not None and (len(q) != 7 or not np.isfinite(q).all()):
            q = None
        home_q = [float(v) for v in d["home_q_rad"]] if d.get("home_q_rad") is not None else None
        if home_q is not None and (len(home_q) != 7 or not np.isfinite(home_q).all()):
            home_q = None
        xyz = [float(v) for v in d["flange_xyz_m"]] if "flange_xyz_m" in d else None
        rpy = [float(v) for v in d["flange_rpy_rad"]] if "flange_rpy_rad" in d else None
        pose = [*xyz, *rpy] if (xyz and rpy and len(xyz) == 3 and len(rpy) == 3 and np.isfinite([*xyz, *rpy]).all()) else None
        if q is None and pose is None:
            return None
        return {"q": q, "home_q": home_q, "pose": pose, "approach_mm": float(d.get("approach_mm", 0.0)), "release_mm": float(d.get("release_mm", 90.0))}
    except (OSError, KeyError, TypeError, ValueError):
        return None


def pose6(matrix):
    m = np.asarray(matrix, dtype=float)
    R = m[:3, :3]
    h = np.hypot(R[0, 0], R[1, 0])
    pitch = float(np.arctan2(-R[2, 0], h))
    rpy = [0.0, pitch, float(np.arctan2(-R[0, 1], R[1, 1]))] if h < 1e-10 else [
        float(np.arctan2(R[2, 1], R[2, 2])), pitch, float(np.arctan2(R[1, 0], R[0, 0]))
    ]
    return [*m[:3, 3].tolist(), *rpy]


def table_z(plane, xy):
    return -(np.asarray(xy) @ plane[:2] + plane[3]) / plane[2]


def classify_grasp(T_ggx):
    """按夹爪接近轴（+Z）与基座竖直向下（-Z）的夹角分类：顶抓 / 侧抓 / 斜抓。"""
    down_cos = float(-T_ggx[2, 2])
    if down_cos >= 0.707:
        return "顶抓"
    if down_cos <= 0.342:
        return "侧抓"
    return "斜抓"


# ---------------------------- 相机采集 ----------------------------

def camera_worker(fd):
    from importlib.machinery import EXTENSION_SUFFIXES, ExtensionFileLoader, FileFinder
    from importlib.util import module_from_spec
    import pyorbbecsdk as sdk

    if not hasattr(sdk, "Context"):
        spec = FileFinder(str(Path(sdk.__file__).resolve().parent.parent), (ExtensionFileLoader, EXTENSION_SUFFIXES)).find_spec("pyorbbecsdk")
        if spec is None:
            raise RuntimeError("相机环境缺少 pyorbbecsdk 原生扩展")
        sdk = module_from_spec(spec)
        spec.loader.exec_module(sdk)
        sys.modules["pyorbbecsdk"] = sdk
    sys.path.insert(0, str(VISION_DIR))
    from camera import open_rgbd, read_rgbd

    with socket.socket(fileno=fd) as stream:
        try:
            with open_rgbd(match_raw_rgb=True) as (pipeline, align):
                while not select([stream], [], [], 0)[0]:
                    frame = read_rgbd(pipeline, align)
                    if frame is None:
                        continue
                    _, bgr, depth = frame
                    stream.sendall(FRAME_HEADER.pack(*depth.shape))
                    stream.sendall(np.ascontiguousarray(bgr, dtype=np.uint8))
                    stream.sendall(np.ascontiguousarray(depth, dtype="<f4"))
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            msg = str(exc).encode("utf-8")
            with suppress(OSError):
                stream.sendall(FRAME_HEADER.pack(0, len(msg)) + msg)


class CameraStream:
    def __init__(self, python_bin):
        self.rx, tx = socket.socketpair()
        self.proc = subprocess.Popen(
            [python_bin, "-B", str(Path(__file__).resolve()), "--camera-fd", str(tx.fileno())],
            pass_fds=(tx.fileno(),), start_new_session=True,
        )
        tx.close()
        self.latest, self.error = Queue(maxsize=1), None
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        with suppress(OSError), self.rx.makefile("rb") as src:
            while len(hdr := src.read(FRAME_HEADER.size)) == FRAME_HEADER.size:
                h, w = FRAME_HEADER.unpack(hdr)
                if h == 0:
                    self.error = src.read(w).decode("utf-8", errors="replace")
                    return
                rgb_b, dep_b = src.read(h * w * 3), src.read(h * w * 4)
                if len(rgb_b) != h * w * 3 or len(dep_b) != h * w * 4:
                    return
                with suppress(Empty):
                    self.latest.get_nowait()
                self.latest.put_nowait((np.frombuffer(rgb_b, np.uint8).reshape(h, w, 3), np.frombuffer(dep_b, "<f4").reshape(h, w)))

    def close(self):
        with suppress(OSError):
            self.rx.shutdown(socket.SHUT_RDWR)
            self.rx.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


# ---------------------------- 点云与几何（PCA/OBB 对照） ----------------------------

def pointcloud(mask, depth_mm, bgr, calib):
    import cv2

    h, w = depth_mm.shape
    if (w, h) != calib["wh"]:
        raise RuntimeError(f"相机分辨率 {w}x{h} 与标定 {calib['wh'][0]}x{calib['wh'][1]} 不一致")
    v, u = np.nonzero(mask & np.isfinite(depth_mm) & (depth_mm > 0))
    if not len(u):
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)
    rays = cv2.undistortPoints(np.column_stack((u, v)).astype(np.float64).reshape(-1, 1, 2), calib["K"], calib["dist"]).reshape(-1, 2)
    z = depth_mm[v, u].astype(np.float64) / 1000.0
    T = calib["T"]
    return (T[:3, :3] @ np.vstack((rays.T * z, z)) + T[:3, 3:4]).T, bgr[v, u, ::-1]


def fit_table(scene_pts, target_pts):
    if len(scene_pts) < 40:
        raise ValueError("桌面周围有效深度点不足")
    rng = np.random.default_rng(19)
    pts = scene_pts[rng.choice(len(scene_pts), 3000, replace=False)] if len(scene_pts) > 3000 else scene_pts
    a, b, c = pts[rng.integers(len(pts), size=(128, 3))].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=1)
    ok = (norm > 1e-9) & (np.abs(n[:, 2]) >= np.cos(np.deg2rad(20.0)) * norm)
    n, a = n[ok] / norm[ok, None], a[ok]
    n *= np.where(n[:, 2:] > 0, 1.0, -1.0)
    off = -np.einsum("ij,ij->i", n, a)
    x, y = np.median(target_pts[:, :2], axis=0)
    bot = np.quantile(target_pts[:, 2], 0.10)
    z_est = -(n[:, 0] * x + n[:, 1] * y + off) / n[:, 2]
    ok = (bot - 0.40 <= z_est) & (z_est <= bot + 0.008)
    if not ok.any():
        raise ValueError("目标下方未找到水平桌面")
    n, off = n[ok], off[ok]
    inliers = np.abs(np.einsum("ij,kj->ik", pts, n) + off) <= 0.004
    best = int(inliers.sum(axis=0).argmax())
    if inliers[:, best].sum() < max(40, len(pts) * 0.20):
        raise ValueError("桌面 RANSAC 内点不足")
    sup = pts[inliers[:, best]]
    ctr = sup.mean(axis=0)
    _, _, vt = np.linalg.svd(sup - ctr, full_matrices=False)
    vn = vt[-1] if vt[-1, 2] > 0 else -vt[-1]
    return np.r_[vn, -vn @ ctr]


def largest_component(points, voxel=0.007):
    cells, inv, counts = np.unique(np.floor(points / voxel).astype(int), axis=0, return_inverse=True, return_counts=True)
    pending = {tuple(c): i for i, c in enumerate(cells)}
    best, best_n = [], 0
    while pending:
        cell, i = pending.popitem()
        q, comp = deque([cell]), [i]
        while q:
            x, y, z = q.popleft()
            for dx, dy, dz in NEIGHBORS:
                if (j := pending.pop((x + dx, y + dy, z + dz), None)) is not None:
                    comp.append(j)
                    q.append((x + dx, y + dy, z + dz))
        if (n := int(counts[comp].sum())) > best_n:
            best, best_n = comp, n
    keep = np.zeros(len(cells), dtype=bool)
    keep[best] = True
    return keep[inv]


def analyze_geometry(raw_pts, raw_rgb, near_pts, margin_mm=MARGIN_MM):
    import cv2

    if len(raw_pts) < 25:
        raise ValueError("目标有效深度点不足")
    plane = fit_table(near_pts, raw_pts)
    above = raw_pts @ plane[:3] + plane[3] > 0.003
    pts, rgb = raw_pts[above], raw_rgb[above]
    if len(pts) < 25:
        raise ValueError("桌面上方目标点不足")
    if len(pts) > 30000:
        step = int(np.ceil(len(pts) / 30000))
        pts, rgb = pts[::step], rgb[::step]
    keep = largest_component(pts)
    pts, rgb = pts[keep], rgb[keep]
    if len(pts) < 25:
        raise ValueError("目标连通点云不足")

    xy = pts[:, :2]
    hull = cv2.convexHull(np.ascontiguousarray(xy, dtype=np.float32))
    corners = cv2.boxPoints(cv2.minAreaRect(hull)).astype(float)
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges[:2], axis=1)
    length, width = np.sort(lengths)[::-1]
    c_xy = corners.mean(axis=0)
    top, bot = float(pts[:, 2].max()), min(float(table_z(plane, c_xy)), float(pts[:, 2].min()))
    height = top - bot
    eigval, eigvec = np.linalg.eigh(np.cov(xy, rowvar=False))
    perim = cv2.arcLength(hull, True)
    circ = 4.0 * np.pi * cv2.contourArea(hull) / max(perim * perim, 1e-12)
    if length / max(width, 1e-6) <= 1.15 or circ >= 0.88 or eigval[-1] <= 1.15 * eigval[0]:
        principal = closing = None
        grip_w = 2.0 * cv2.minEnclosingCircle(hull)[1]
    else:
        principal = eigvec[:, -1]
        short = int(np.argmin(lengths))
        closing = edges[short] / lengths[short]
        grip_w = float(np.ptp(xy @ closing))
    return {
        "pts": pts, "rgb": rgb, "plane": plane, "corners": corners,
        "center": np.r_[c_xy, (top + bot) / 2.0], "grip": np.r_[c_xy, bot + 0.5 * height],
        "dims_mm": np.array([length, width, height]) * 1000.0,
        "principal": principal, "closing": closing,
        "width_mm": grip_w * 1000.0, "opening_mm": grip_w * 1000.0 + margin_mm,
    }


def surrounding_mask(mask):
    import cv2

    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    pad = max(48, round(0.40 * max(x2 - x1, y2 - y1)))
    area = np.zeros_like(mask, dtype=bool)
    area[max(0, y1 - pad):min(h, y2 + pad):SCENE_STEP, max(0, x1 - pad):min(w, x2 + pad):SCENE_STEP] = True
    return area & ~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def complete_25d(mask, meas_pts, meas_rgb, plane, calib, voxel=0.005):
    """通用 2.5D 轮廓挤出补全：将实测表面点沿桌面法向挤出至桌面，并用 2D 掩膜剪影裁切悬空区，取外表面。"""
    import cv2

    if plane is None or len(meas_pts) < 20:
        return meas_pts, meas_rgb
    n, d = plane[:3], float(plane[3])
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    u, v, h = meas_pts @ e1, meas_pts @ e2, meas_pts @ n + d
    h_max = float(np.quantile(h, 0.99))
    if h_max < 0.012:
        return meas_pts, meas_rgb

    u0, v0 = float(u.min()), float(v.min())
    iu, iv = np.floor((u - u0) / voxel).astype(int), np.floor((v - v0) / voxel).astype(int)
    nu, nv, nh = int(iu.max()) + 1, int(iv.max()) + 1, int(np.ceil(h_max / voxel)) + 1
    if nu * nv * nh > 400000:
        return meas_pts, meas_rgb

    top_map = np.zeros((nu, nv), dtype=np.float32)
    np.maximum.at(top_map, (iu, iv), h.astype(np.float32))
    k3 = np.ones((3, 3), np.uint8)
    holes = cv2.morphologyEx((top_map > 0).astype(np.uint8), cv2.MORPH_CLOSE, k3).astype(bool) & (top_map == 0)
    if holes.any():
        top_map[holes] = cv2.dilate(top_map, k3)[holes]

    hs = (np.arange(nh) + 0.5) * voxel
    occ = (top_map[:, :, None] > 0.004) & (hs[None, None, :] >= 0.004) & (hs[None, None, :] <= top_map[:, :, None] + 1e-4)
    gi, gj, gk = np.nonzero(occ)
    if not len(gi):
        return meas_pts, meas_rgb

    origin = -d * n
    cand = origin + (u0 + (gi + 0.5) * voxel)[:, None] * e1 + (v0 + (gj + 0.5) * voxel)[:, None] * e2 + hs[gk][:, None] * n
    T_inv = np.linalg.inv(calib["T"])
    cam = cand @ T_inv[:3, :3].T + T_inv[:3, 3]
    uv, _ = cv2.projectPoints(cam, np.zeros((3, 1)), np.zeros((3, 1)), calib["K"], calib["dist"])
    uv = np.round(uv.reshape(-1, 2)).astype(int)
    H_img, W_img = mask.shape
    in_img = (uv[:, 0] >= 0) & (uv[:, 0] < W_img) & (uv[:, 1] >= 0) & (uv[:, 1] < H_img) & (cam[:, 2] > 0.05)
    valid = np.zeros(len(cand), dtype=bool)
    idx = np.flatnonzero(in_img)
    valid[idx] = mask[uv[idx, 1], uv[idx, 0]]

    occ[:] = False
    occ[gi[valid], gj[valid], gk[valid]] = True
    pad = np.pad(occ, 1, constant_values=False)
    interior = (occ & pad[:-2, 1:-1, 1:-1] & pad[2:, 1:-1, 1:-1]
                & pad[1:-1, :-2, 1:-1] & pad[1:-1, 2:, 1:-1]
                & pad[1:-1, 1:-1, :-2] & pad[1:-1, 1:-1, 2:])
    si, sj, sk = np.nonzero(occ & ~interior)
    if not len(si):
        return meas_pts, meas_rgb

    surf_pts = origin + (u0 + (si + 0.5) * voxel)[:, None] * e1 + (v0 + (sj + 0.5) * voxel)[:, None] * e2 + hs[sk][:, None] * n
    surf_rgb = np.tile(np.median(meas_rgb, axis=0).astype(np.uint8), (len(surf_pts), 1))
    merged_pts = np.vstack([meas_pts, surf_pts])
    merged_rgb = np.vstack([meas_rgb, surf_rgb])
    _, uniq = np.unique(np.floor(merged_pts / 0.004).astype(np.int32), axis=0, return_index=True)
    return merged_pts[uniq], merged_rgb[uniq]


# ---------------------------- 机械臂通信 ----------------------------

class RobotClient:
    """启动即预连 pick_motion.py；control() 绕开队列直发，永不阻塞。"""

    def __init__(self, python_bin, speed, timeout):
        self.cmd = [python_bin, "-Bu", str(ROOT / "pick_motion.py"), "--speed", str(speed), "--timeout", str(timeout)]
        self.write_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def _send(self, payload):
        with self.write_lock:
            if self.proc is None or self.proc.poll() is not None:
                self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()

    def control(self, action):
        self._send({"action": action})

    def call(self, payload):
        def _run():
            self._send(payload)
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("运动进程已退出")
            return json.loads(line)
        return self.executor.submit(_run).result()

    def close(self):
        with suppress(Exception):
            self._send({"action": "quit"})
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=2)
        self.executor.shutdown(wait=False)


# ---------------------------- 界面与 3D 预览 ----------------------------

def get_font(size=15):
    if size not in _FONTS:
        from PIL import ImageFont
        path = next((p for p in FONTS if Path(p).is_file()), None)
        _FONTS[size] = ImageFont.truetype(path, size) if path else ImageFont.load_default(size)
    return _FONTS[size]


def paint_overlay(image, status, info_lines, filter_mode, show_all, complete_on):
    from PIL import Image, ImageDraw

    drawn = Image.fromarray(image[:, :, ::-1])
    draw = ImageDraw.Draw(drawn)
    rows = (
        (("确认抓取", "grasp"), ("投放", "place"), ("回原位", "home"), ("急停", "estop"), ("复位", "reset"), ("使能", "enable")),
        (("上一姿态", "prev"), ("下一姿态", "next"), (f"筛选:{filter_mode}", "filter"),
         ("显示:前5" if show_all else "显示:单个", "view_mode"),
         ("2.5D补全:开" if complete_on else "2.5D补全:关", "complete"), ("重算", "replan")),
    )
    rects = []
    for r_idx, row in enumerate(rows):
        left, top = 8, 6 + r_idx * 34
        for label, action in row:
            w = 22 + 14 * len(label)
            rect = (left, top, left + w, top + 28)
            bg = ((165, 28, 28) if action == "estop"
                  else (45, 90, 145) if action in ("reset", "enable")
                  else (35, 110, 75) if action in ("prev", "next", "filter", "view_mode", "complete")
                  else (45, 45, 45))
            draw.rectangle(rect, fill=bg, outline=(235, 235, 235))
            draw.text((left + 8, top + 5), label, fill=(255, 255, 255), font=get_font(15))
            rects.append((action, rect))
            left += w + 6
    for i, text in enumerate(info_lines):
        draw.text((10, 76 + 22 * i), text, fill=(255, 255, 0), font=get_font(15))
    if status:
        h = image.shape[0]
        draw.rectangle((0, h - 30, image.shape[1], h), fill=(25, 25, 25))
        draw.text((10, h - 25), status, fill=(0, 235, 235), font=get_font(15))
    image[:] = np.asarray(drawn)[:, :, ::-1]
    return rects


class Preview3D:
    def __init__(self, on_key):
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib import font_manager as fm
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

        self.plt = plt
        if (cjk := next((p for p in FONTS if Path(p).is_file()), None)):
            fm.fontManager.addfont(cjk)
            matplotlib.rcParams["font.sans-serif"] = [fm.FontProperties(fname=cjk).get_name(), "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
        matplotlib.rcParams["keymap.save"] = matplotlib.rcParams["keymap.quit"] = []
        self.fig = plt.figure("NERO Pick - 3D", figsize=(6.5, 6.0))
        with suppress(Exception):
            self.fig.canvas.manager.window.wm_geometry("+660+60")
        self.ax = self.fig.add_subplot(projection="3d")
        self.ax.set(xlabel="Base X (m)", ylabel="Base Y (m)", zlabel="Base Z (m)")
        self.ax.set_box_aspect((1, 1, 1))
        for axis, color, label in zip(np.eye(3), ("crimson", "seagreen", "royalblue"), "XYZ"):
            self.ax.quiver(0, 0, 0, *axis, length=0.10, color=color, linewidth=1.8)
            self.ax.text(*(axis * 0.115), "+" + label, color=color)
        self.dots = self.ax.scatter([], [], [], s=5, depthshade=False)
        self.scene_dots = self.ax.scatter([], [], [], s=2, color="gray", alpha=0.18, depthshade=False)
        self.table = Poly3DCollection([], facecolors="lightgray", edgecolors="gray", alpha=0.22)
        self.obb = Line3DCollection([], colors="deepskyblue", linewidths=1.5)
        self.pca = Line3DCollection([], colors="purple", linewidths=2.0)
        self.pca_jaw = Line3DCollection([], colors="darkorange", linewidths=2.2)
        self.meshes = [Line3DCollection([], colors=c, linewidths=1.0, alpha=0.90) for c in RANK_COLORS]
        self.guides = [Line3DCollection([], colors=c, linewidths=2.0, alpha=0.98) for c in RANK_COLORS]
        self.rank_txt = [self.ax.text2D(0.02, 0.96 - i * 0.038, "", color=c, transform=self.ax.transAxes, fontsize=9)
                         for i, c in enumerate(RANK_COLORS)]
        for art in (self.table, self.obb, self.pca, self.pca_jaw, *self.meshes, *self.guides):
            self.ax.add_collection3d(art, autolim=False)
        self.focus = np.zeros(3)
        self.set_view(0.20)
        self.fig.canvas.mpl_connect("scroll_event", lambda e: (self.set_view(max(0.005, np.ptp(self.ax.get_xlim()) / 2 * 0.85 ** e.step)), self.fig.canvas.draw_idle()))
        self.fig.canvas.mpl_connect("key_press_event", lambda e: on_key(e.key))
        self.fig.canvas.mpl_connect("close_event", lambda _e: on_key("q"))
        plt.show(block=False)

    def set_view(self, half):
        lo, hi = self.focus - half, self.focus + half
        self.ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))

    def render(self, scene, filtered_plans, sel_idx, show_all, show_pca, title, fit=False):
        pts, rgb = (scene["target"], scene["target_rgb"]) if scene else (np.empty((0, 3)), np.empty((0, 3)))
        if fit and len(pts):
            self.focus = pts.mean(axis=0)
            self.set_view(max(float(np.abs(pts - self.focus).max()), 0.16) * 1.25)
        s = max(1, (len(pts) + 3999) // 4000)
        self.dots.set_offsets(pts[::s, :2])
        self.dots.set_3d_properties(pts[::s, 2], "z")
        self.dots.set_facecolors(rgb[::s] / 255.0 if len(pts) else [])

        obs = scene["obstacles"] if scene else np.empty((0, 3))
        os_step = max(1, (len(obs) + 2999) // 3000)
        self.scene_dots.set_offsets(obs[::os_step, :2])
        self.scene_dots.set_3d_properties(obs[::os_step, 2], "z")

        g = scene["geom"] if scene else None
        self.table.set_verts([np.c_[p := g["center"][:2] + 1.5 * (g["corners"] - g["center"][:2]), table_z(g["plane"], p)]] if g else [])
        if g is not None and show_pca:
            z0, z1 = g["center"][2] + np.array([-0.5, 0.5]) * (g["dims_mm"][2] / 1000.0)
            bot, top = np.c_[g["corners"], np.full(4, z0)], np.c_[g["corners"], np.full(4, z1)]
            self.obb.set_segments([*zip(bot, np.roll(bot, -1, axis=0)), *zip(top, np.roll(top, -1, axis=0)), *zip(bot, top)])
            if g["principal"] is not None:
                pv = np.r_[g["principal"], 0.0] * (g["dims_mm"][0] / 2000.0)
                a, b = g["grip"] + np.array([[-0.5], [0.5]]) * (g["opening_mm"] / 1000.0) * np.r_[g["closing"], 0.0]
                self.pca.set_segments([[g["center"] - pv, g["center"] + pv]])
                self.pca_jaw.set_segments([[a, b]])
            else:
                self.pca.set_segments([])
                self.pca_jaw.set_segments([])
        else:
            for art in (self.obb, self.pca, self.pca_jaw):
                art.set_segments([])

        for i in range(len(RANK_COLORS)):
            self.meshes[i].set_segments([])
            self.guides[i].set_segments([])
            self.rank_txt[i].set_text("")

        if filtered_plans:
            sel_idx = max(0, min(sel_idx, len(filtered_plans) - 1))
            if show_all:
                shown = list(enumerate(filtered_plans[:len(RANK_COLORS)]))
            else:
                shown = [(sel_idx, filtered_plans[sel_idx])]
            for slot, (idx, p) in enumerate(shown):
                self.meshes[slot].set_segments(p["mesh_edges"])
                self.guides[slot].set_segments(p["guides"])
                mark = "▶ " if idx == sel_idx else ""
                self.rank_txt[slot].set_text(
                    f"{mark}{idx + 1}/{len(filtered_plans)} (#{p['rank']} {p['kind']}) | "
                    f"张口 {p['open_mm']:.1f} mm | 接触 {p['contact_mm']:.1f} mm | 最大转角 {p['max_jump_deg']:.0f}°"
                )
        self.ax.set_title(title, fontsize=10)
        self.fig.canvas.draw_idle()


# ---------------------------- 规划、保存与环境工具 ----------------------------

def prepare_display():
    if not os.environ.get("DISPLAY"):
        rt = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        with suppress(OSError, subprocess.SubprocessError):
            res = subprocess.run(["systemctl", "--user", "show-environment"], env={**os.environ, "XDG_RUNTIME_DIR": rt},
                                 capture_output=True, text=True, check=True, timeout=2)
            for line in res.stdout.splitlines():
                k, _, v = line.partition("=")
                if k in ("DISPLAY", "XAUTHORITY") and v:
                    os.environ[k] = v
        if not os.environ.get("DISPLAY"):
            raise RuntimeError("未找到桌面 DISPLAY")
    if which("xdpyinfo"):
        subprocess.run(["xdpyinfo"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=3)


@contextmanager
def terminal_keys():
    if not sys.stdin.isatty() or os.tcgetpgrp(sys.stdin.fileno()) != os.getpgrp():
        yield None
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    try:
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old)


def build_plans(inference, filtered, approach_mm, lift_mm, ref_q=None):
    sys.path.insert(0, str(YOLO_DIR))
    from graspgen_nero import transform

    edges = [np.asarray(e).reshape(-1, 2, 3) for e in inference["mesh_parts_edges"]]
    accepted = sorted((c for c in filtered["candidates"] if c["filter_stage"] == "passed"), key=lambda c: c["filtered_rank"])
    plans = []
    for c in accepted:
        q_pre = [float(v) for v in c["approach_q_rad"][0]]
        q_grasp = [float(v) for v in c["grasp_q_rad"]]
        T_pre = np.asarray(c["T_base_from_sdk_flange_pregrasp"], float)
        T_grasp = np.asarray(c["T_base_from_sdk_flange"], float)
        T_lift = T_grasp.copy()
        T_lift[2, 3] += lift_mm / 1000.0
        T_ggx = np.asarray(c["T_base_from_ggx_root"], float)
        shift = np.array([c["opening_mm"] / 2000.0, 0.0, 0.0])
        fingers = np.asarray(inference["finger_spans"]) + np.array([-shift, shift])[:, None, :]
        guides = transform(np.concatenate((np.array([
            [[0.0, 0.0, 0.0], fingers[:, 0].mean(axis=0).tolist()],
            fingers[:, 0].tolist(),
            [[0.0, 0.0, -approach_mm / 1000.0], [0.0, 0.0, 0.0]],
        ]), fingers)), T_ggx)
        jump_deg = float(np.degrees(np.max(np.abs(np.asarray(q_pre) - np.asarray(ref_q))))) if ref_q is not None else 0.0
        plans.append({
            "rank": c["filtered_rank"], "kind": classify_grasp(T_ggx),
            "score": float(c["score"]), "ranking_score": float(c["ranking_score"]),
            "max_jump_deg": jump_deg,
            "open_mm": float(c["opening_mm"]), "contact_mm": float(c["observed_contact_width_mm"]),
            "approach_q": q_pre, "grasp_q": q_grasp,
            "T_pregrasp": T_pre, "T_grasp": T_grasp, "T_lift": T_lift,
            "grasp_pose": pose6(T_grasp), "lift_pose": pose6(T_lift),
            "mesh_edges": transform(np.concatenate((edges[0], edges[1] - shift, edges[2] + shift)), T_ggx),
            "guides": guides,
        })
    return plans, len(plans), len(filtered["candidates"])


def filter_plans(plans, mode):
    return plans if mode == "全部" else [p for p in plans if p["kind"] == mode]


def save_results(scene, plans, calib):
    if scene is None:
        return None
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("pick_%Y%m%d_%H%M%S")
    np.savez_compressed(RESULTS_DIR / f"{stamp}.npz", target=scene["target"].astype(np.float32), obstacles=scene["obstacles"].astype(np.float32))
    record = {
        "timestamp": scene["timestamp"], "calibration": calib["path"], "T_base_from_rgb": calib["T"].tolist(),
        "click_xy": scene["click"],
        "plane": scene["plane"].tolist() if scene["plane"] is not None else None,
        "pca_obb": None if scene["geom"] is None else {
            "dims_mm": scene["geom"]["dims_mm"].tolist(), "width_mm": scene["geom"]["width_mm"], "opening_mm": scene["geom"]["opening_mm"],
        },
        "plans": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items() if k not in ("mesh_edges", "guides")} for p in plans],
    }
    out = RESULTS_DIR / f"{stamp}.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存 {out}", flush=True)
    return out


# ---------------------------- 主循环 ----------------------------

def run(args):
    for k, p in (("YOLO_CONFIG_DIR", ".yolo-config"), ("XDG_CACHE_HOME", ".cache"), ("MPLCONFIGDIR", ".cache/matplotlib")):
        os.environ.setdefault(k, str(YOLO_DIR / p))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("CUDA_CACHE_DISABLE", "1")
    prepare_display()

    import cv2
    from ultralytics import SAM
    sys.path.insert(0, str(YOLO_DIR))
    from graspgen_nero import MIN_POINTS, GraspGenClient, NeroFilterClient, grasp_candidates

    calib, drop_cfg = load_calibration(args.calib), load_drop(args.drop_json)
    sam_path = args.sam_model or next((p for p in SAM_CANDIDATES if p.is_file()), None)
    if sam_path is None or not Path(sam_path).is_file():
        raise FileNotFoundError("未找到 SAM 权重（sam2.1_s.pt 或 mobile_sam.pt）")
    sam_name = Path(sam_path).stem
    print(f"[SAM] 加载 {sam_path}", flush=True)
    sam = SAM(str(sam_path))
    sam_lock = threading.Lock()
    ggx, flt = GraspGenClient(GRASPGEN_ROOT), NeroFilterClient(GRASPGEN_ROOT)
    robot = RobotClient(args.robot_python, args.speed, args.timeout) if args.robot else None
    camera = CameraStream(args.robot_python)

    cv2.namedWindow(WINDOW_RGB, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_RGB, 640, 380)
    cv2.moveWindow(WINDOW_RGB, 20, 60)

    lock = threading.RLock()
    st = {
        "bundle": (None, []), "sel_idx": 0, "filter_idx": 0, "show_all": False, "pca": True,
        "complete": args.complete, "status": "就绪 · 左击点选或拖框框选整物", "busy": False, "gen": 0,
        "repaint": True, "fit": False, "stop": False, "prompt": None, "drag": None, "mask": None, "btns": [],
    }
    latest_frame = [None, None]

    def set_status(text):
        with lock:
            st["status"], st["repaint"] = text, True
        print(f"[状态] {text}", flush=True)

    def send_control(act, label):
        if robot is None:
            return set_status(f"未连机械臂（--no-robot）· 无法{label}")
        robot.control(act)
        set_status(f"已发送{label}")

    def active_plans():
        _, plans = st["bundle"]
        return filter_plans(plans, FILTER_MODES[st["filter_idx"]])

    def step_candidate(delta=0, exact=None):
        with lock:
            fplans = active_plans()
            if not fplans:
                mode = FILTER_MODES[st["filter_idx"]]
                msg = f"当前筛选[{mode}]无可用姿态"
            else:
                st["sel_idx"] = (max(0, min(exact, len(fplans) - 1)) if exact is not None
                                 else (st["sel_idx"] + delta) % len(fplans))
                p = fplans[st["sel_idx"]]
                st["show_all"] = False
                st["repaint"] = True
                msg = f"已选 {st['sel_idx'] + 1}/{len(fplans)} · #{p['rank']} {p['kind']} · 张口 {p['open_mm']:.1f} mm · 转角 {p['max_jump_deg']:.0f}°"
        set_status(msg)

    def cycle_filter():
        with lock:
            st["filter_idx"] = (st["filter_idx"] + 1) % len(FILTER_MODES)
            st["sel_idx"] = 0
            mode = FILTER_MODES[st["filter_idx"]]
            fplans = active_plans()
            st["repaint"] = True
            if fplans:
                p = fplans[0]
                msg = f"筛选[{mode}] · 共 {len(fplans)} 个 · 当前 1/{len(fplans)} #{p['rank']} 张口 {p['open_mm']:.1f} mm"
            else:
                msg = f"筛选[{mode}] · 0 个候选"
        set_status(msg)

    def start_plan(prompt):
        """prompt: ('point', (x, y)) 或 ('box', (x1, y1, x2, y2))"""
        bgr, depth = latest_frame
        if bgr is None or depth is None:
            return
        h, w = bgr.shape[:2]
        kind, val = prompt
        if kind == "point":
            x, y = val
            if not (0 <= x < w and 0 <= y < h):
                return
            tag = f"点({x},{y})"
        else:
            x1, y1, x2, y2 = max(0, min(val[0], val[2])), max(0, min(val[1], val[3])), min(w - 1, max(val[0], val[2])), min(h - 1, max(val[1], val[3]))
            if x2 - x1 < 6 or y2 - y1 < 6:
                return
            prompt = ("box", (x1, y1, x2, y2))
            tag = f"框({x1},{y1}-{x2},{y2})"
        bgr_snap, dep_snap = bgr.copy(), depth.copy()
        with lock:
            st["gen"] += 1
            gen = st["gen"]
            st.update(prompt=prompt, sel_idx=0, filter_idx=0, show_all=False, repaint=True)
        set_status(f"{sam_name} 分割 {tag} …")

        def worker():
            try:
                t0 = time.monotonic()
                with sam_lock:
                    if prompt[0] == "box":
                        res_sam = sam.predict(bgr_snap, bboxes=[list(prompt[1])], device=0, verbose=False)[0]
                    else:
                        res_sam = sam.predict(bgr_snap, points=[list(prompt[1])], labels=[1], device=0, verbose=False)[0]
                if res_sam.masks is None or not len(res_sam.masks.data):
                    return set_status("MobileSAM 未分割出掩膜")
                mask = (res_sam.masks.data[0].cpu().numpy() > 0.5)
                sam_ms = (time.monotonic() - t0) * 1000.0

                raw_pts, raw_rgb = pointcloud(mask, dep_snap, bgr_snap, calib)
                near_pts, _ = pointcloud(surrounding_mask(mask), dep_snap, bgr_snap, calib)
                grid = np.zeros_like(mask)
                grid[::SCENE_STEP, ::SCENE_STEP] = True
                obs_pts, _ = pointcloud((~mask) & grid, dep_snap, bgr_snap, calib)
                try:
                    geom = analyze_geometry(raw_pts, raw_rgb, near_pts, args.margin_mm)
                    t_pts, t_rgb, plane = geom["pts"], geom["rgb"], geom["plane"]
                    with lock:
                        do_comp = st["complete"]
                    if do_comp:
                        n_raw = len(t_pts)
                        t_pts, t_rgb = complete_25d(mask, t_pts, t_rgb, plane, calib)
                        print(f"[2.5D补全] {n_raw} -> {len(t_pts)} 点", flush=True)
                except ValueError as exc:
                    geom, t_pts, t_rgb, plane = None, raw_pts, raw_rgb, None
                    print(f"[几何] {exc}", flush=True)
                if len(t_pts) < MIN_POINTS:
                    with lock:
                        if gen == st["gen"]:
                            st["mask"] = mask
                    return set_status(f"目标有效深度点不足 ({len(t_pts)} < {MIN_POINTS})")

                scene = {"click": prompt[1], "target": t_pts, "target_rgb": t_rgb, "obstacles": obs_pts,
                         "plane": plane, "geom": geom, "timestamp": datetime.now().astimezone().isoformat()}
                with lock:
                    if gen != st["gen"]:
                        return
                    st.update(bundle=(scene, []), mask=mask, fit=True, repaint=True)
                set_status(f"分割完成 ({sam_ms:.0f} ms, {len(t_pts)} 点) · GraspGen-X 推理与筛选中 …")

                ref_q, real_q = [0.0] * 7, None
                with lock:
                    busy = st["busy"]
                if robot is not None and not busy:
                    with suppress(Exception):
                        r = robot.call({"action": "status"})
                        if r.get("ok"):
                            real_q = list(r["q"])
                            ref_q = np.clip(real_q, SDK_LIMITS_RAD[0] + 0.005, SDK_LIMITS_RAD[1] - 0.005).tolist()
                inf = ggx.submit(t_pts).result()
                res = flt.submit({
                    "candidates": grasp_candidates(inf, plane), "plane": plane, "target": t_pts, "scene": obs_pts,
                    "settings": {"approach_mm": args.approach_mm, "reference_q_rad": ref_q,
                                 "motion_weight": args.motion_weight, "margin_mm": args.margin_mm},
                }).result()
                plans, n_ok, n_all = build_plans(inf, res, args.approach_mm, args.lift_mm, real_q)
                dt = inf["seconds"] + res["seconds"]
                counts_kind = {k: sum(1 for p in plans if p["kind"] == k) for k in ("顶抓", "侧抓", "斜抓")}
                print(f"\n分割 {tag} · 通过 {n_ok}/{n_all} ({dt:.2f} s) · 顶抓 {counts_kind['顶抓']} / 侧抓 {counts_kind['侧抓']} / 斜抓 {counts_kind['斜抓']}", flush=True)
                print("  " + " · ".join(f"{n} {res['stage_counts'][k]}" for k, n in STAGE_LABELS.items()), flush=True)
                for p in plans[:10]:
                    print(f"  #{p['rank']} [{p['kind']}] 综合 {p['ranking_score']:.3f} · 张口 {p['open_mm']:.1f} mm · 最大转角 {p['max_jump_deg']:.0f}°", flush=True)
                with lock:
                    if gen != st["gen"]:
                        return
                    st.update(bundle=(scene, plans), sel_idx=0, fit=True, repaint=True)
                if plans:
                    p0 = plans[0]
                    set_status(f"通过 {n_ok}/{n_all} (顶{counts_kind['顶抓']} 侧{counts_kind['侧抓']} 斜{counts_kind['斜抓']}) · 当前 1/{n_ok} {p0['kind']} 张口 {p0['open_mm']:.1f} mm 转角 {p0['max_jump_deg']:.0f}°")
                else:
                    set_status(f"0/{n_all} 通过 · 无可行抓取姿态")
            except Exception as exc:
                set_status(f"规划失败 · {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def start_motion(kind):
        if robot is None:
            return set_status("未连机械臂（--no-robot）")
        err_msg = None
        with lock:
            if st["busy"]:
                err_msg = "上一动作还在执行（按 E 可随时急停）"
            elif kind == "grasp":
                fplans = active_plans()
                if not fplans:
                    err_msg = "当前没有可执行的抓取姿态"
                else:
                    p = fplans[max(0, min(st["sel_idx"], len(fplans) - 1))]
                    open_cmd = min(95.0, p["open_mm"] + EXTRA_OPEN_MM)
                    payload = {"action": "grasp", "approach_q": p["approach_q"], "grasp_q": p["grasp_q"],
                               "grasp_pose": p["grasp_pose"], "lift_pose": p["lift_pose"],
                               "open_mm": open_cmd, "close_mm": args.close_mm, "force": args.force_n}
                    desc = f"抓取 #{p['rank']} ({p['kind']}) · 张口 {open_cmd:.1f} mm"
            elif kind == "home":
                cfg = load_drop(args.drop_json) or drop_cfg
                hq = cfg["home_q"] if (cfg and cfg.get("home_q") is not None) else None
                if hq is None:
                    err_msg = f"未配置 home_q_rad：{args.drop_json}"
                else:
                    payload = {"action": "home", "home_q": hq}
                    desc = "回原位"
            else:
                cfg = load_drop(args.drop_json) or drop_cfg
                if cfg is None:
                    err_msg = f"未配置投放点：{args.drop_json}"
                else:
                    if cfg["q"] is not None and cfg["approach_mm"] <= 0:
                        payload = {"action": "place", "drop_q": cfg["q"], "home_q": cfg.get("home_q"), "release_mm": cfg["release_mm"], "force": args.force_n}
                    else:
                        drop = list(cfg["pose"])
                        app = [drop[0], drop[1], drop[2] + cfg["approach_mm"] / 1000.0, *drop[3:]] if cfg["approach_mm"] > 0 else None
                        payload = {"action": "place", "approach_pose": app, "drop_pose": drop, "home_q": cfg.get("home_q"), "release_mm": cfg["release_mm"], "force": args.force_n}
                    desc = f"投放并回原位 · 释放 {cfg['release_mm']:.0f} mm"
            if err_msg is None:
                st["busy"] = True
        if err_msg is not None:
            return set_status(err_msg)
        set_status(f"执行：{desc}")

        def worker():
            try:
                res = robot.call(payload)
                set_status(res.get("detail", "完成") if res.get("ok") else f"停止 · {res.get('detail')}")
            except Exception as exc:
                set_status(f"停止 · {exc}")
            finally:
                with lock:
                    st["busy"] = False

        threading.Thread(target=worker, daemon=True).start()

    def on_key(key):
        if key in ("left", 81):
            return step_candidate(delta=-1)
        if key in ("right", 83):
            return step_candidate(delta=+1)
        text = (chr(key) if 0 <= key < 128 else "") if isinstance(key, int) else (key or "")
        low = text.lower()
        if text == "R":
            send_control("reset", "复位")
        elif low == "e":
            send_control("estop", "急停")
        elif low == "n":
            send_control("enable", "使能")
        elif low == "x":
            send_control("disable", "失能")
        elif low in ("q", "escape", "\x1b"):
            st["stop"] = True
        elif low == "f":
            start_motion("grasp")
        elif low == "p":
            start_motion("place")
        elif low == "h":
            start_motion("home")
        elif low == "g" and st["prompt"] is not None:
            start_plan(st["prompt"])
        elif low in ("[", ","):
            step_candidate(delta=-1)
        elif low in ("]", "."):
            step_candidate(delta=+1)
        elif low == "m":
            cycle_filter()
        elif low == "0":
            with lock:
                st["show_all"] = not st["show_all"]
                st["repaint"] = True
        elif low in "123456789" and len(low) == 1:
            step_candidate(exact=int(low) - 1)
        elif low == "a":
            with lock:
                st["pca"], st["repaint"] = not st["pca"], True
        elif low == "c":
            with lock:
                st["complete"] = not st["complete"]
                on = st["complete"]
            set_status(f"2.5D 补全已{'开启' if on else '关闭'}（点重算生效）")
        elif low == "r":
            with lock:
                st["fit"] = st["repaint"] = True
        elif low == "s":
            with lock:
                scene, plans = st["bundle"]
            if (out := save_results(scene, plans, calib)):
                set_status(f"已保存 {out.name}")

    def on_mouse(event, x, y, _f, _d):
        if event == cv2.EVENT_RBUTTONDOWN:
            with lock:
                st["gen"] += 1
                st.update(bundle=(None, []), sel_idx=0, filter_idx=0, prompt=None, drag=None, mask=None, repaint=True)
            return set_status("已清除选择")
        if event == cv2.EVENT_LBUTTONDOWN:
            for act, (x1, y1, x2, y2) in st["btns"]:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    if act in ("grasp", "place", "home"):
                        return start_motion(act)
                    if act in ("estop", "reset", "enable"):
                        return send_control(act, {"estop": "急停", "reset": "复位", "enable": "使能"}[act])
                    if act == "prev":
                        return step_candidate(delta=-1)
                    if act == "next":
                        return step_candidate(delta=+1)
                    if act == "filter":
                        return cycle_filter()
                    if act == "view_mode":
                        with lock:
                            st["show_all"], st["repaint"] = not st["show_all"], True
                        return
                    if act == "complete":
                        with lock:
                            st["complete"] = not st["complete"]
                            on = st["complete"]
                        return set_status(f"2.5D 补全已{'开启' if on else '关闭'}（点重算生效）")
                    if act == "replan" and st["prompt"] is not None:
                        return start_plan(st["prompt"])
                    return
            with lock:
                st["drag"] = (x, y, x, y)
            return
        if event == cv2.EVENT_MOUSEMOVE:
            with lock:
                if st["drag"] is not None:
                    st["drag"] = (st["drag"][0], st["drag"][1], x, y)
            return
        if event == cv2.EVENT_LBUTTONUP:
            with lock:
                drag = st["drag"]
                st["drag"] = None
            if drag is None:
                return
            x0, y0, x1, y1 = drag[0], drag[1], x, y
            if abs(x1 - x0) >= 12 and abs(y1 - y0) >= 12:
                start_plan(("box", (x0, y0, x1, y1)))
            else:
                start_plan(("point", (x0, y0)))

    view = Preview3D(on_key)
    cv2.setMouseCallback(WINDOW_RGB, on_mouse)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: on_key("q"))
    print("左击任意物体 MobileSAM 分割规划 / 右击清除 | 上一/下一姿态(←/→或[/], 1-9) / 筛选(M) / 前5总览(0) / 重算(G) / PCA(A) / 保存(S) | F 抓取, P 投放 | E 急停, Shift+R 复位, N 使能, X 失能, Q/Esc 退出", flush=True)

    last_t, prev_t, fps, frames, next_show = time.monotonic(), None, 0.0, 0, 0.0
    try:
        with terminal_keys() as term:
            while not st["stop"]:
                if term is not None and select([term], [], [], 0)[0]:
                    for b in os.read(term, 32):
                        on_key(b)
                if st["stop"]:
                    break
                try:
                    bgr, depth = camera.latest.get(timeout=0.05)
                except Empty:
                    if not camera.thread.is_alive() or time.monotonic() - last_t > FRAME_TIMEOUT:
                        raise RuntimeError(camera.error or "相机未返回 RGB-D 帧")
                else:
                    frames += 1
                    now = time.monotonic()
                    last_t = now
                    latest_frame[:] = [bgr, depth]
                    if now >= next_show:
                        next_show = now + 0.066  # 显示限 15 FPS，避免 X11/PIL 刷爆
                        fps = (0.85 * fps + 0.15 / max(now - prev_t, 1e-4) if fps else 1.0 / max(now - prev_t, 1e-4)) if prev_t else 0.0
                        prev_t = now
                        img = bgr.copy()
                        with lock:
                            scene, plans = st["bundle"]
                            cur_status, mask, prompt, drag = st["status"], st["mask"], st["prompt"], st["drag"]
                            mode, sel_idx, show_all, comp_on = FILTER_MODES[st["filter_idx"]], st["sel_idx"], st["show_all"], st["complete"]
                            fplans = filter_plans(plans, mode)
                        if mask is not None and mask.shape == img.shape[:2]:
                            tint = img.copy()
                            tint[mask] = (0, 210, 80)
                            cv2.addWeighted(tint, 0.35, img, 0.65, 0, img)
                            ys, xs = np.nonzero(mask)
                            if len(xs):
                                cv2.rectangle(img, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (0, 255, 255), 2)
                        if drag is not None:
                            cv2.rectangle(img, (drag[0], drag[1]), (drag[2], drag[3]), (255, 220, 0), 2)
                        elif prompt is not None:
                            if prompt[0] == "point":
                                cv2.drawMarker(img, prompt[1], (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                            else:
                                x1, y1, x2, y2 = prompt[1]
                                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 180, 0), 1)

                        info = [f"FPS {fps:.1f} | {sam_name} 点选 / 左键拖框选整物"]
                        if fplans:
                            p = fplans[max(0, min(sel_idx, len(fplans) - 1))]
                            info.append(f"姿态 {sel_idx + 1}/{len(fplans)} [{mode}] · #{p['rank']} {p['kind']} · 张口 {p['open_mm']:.1f} mm · 最大转角 {p['max_jump_deg']:.0f}°")
                        elif scene is not None and scene["geom"] is not None:
                            d = scene["geom"]["dims_mm"]
                            info.append(f"点云 {len(scene['target'])} | L/W/H {d[0]:.0f}/{d[1]:.0f}/{d[2]:.0f} mm")
                        st["btns"] = paint_overlay(img, cur_status, info, mode, show_all, comp_on)
                        cv2.imshow(WINDOW_RGB, img)

                with lock:
                    need = st["repaint"]
                    if need:
                        scene, plans = st["bundle"]
                        mode = FILTER_MODES[st["filter_idx"]]
                        fplans = filter_plans(plans, mode)
                        sel_idx, show_all, pca, fit, cur_status = st["sel_idx"], st["show_all"], st["pca"], st["fit"], st["status"]
                        st["repaint"] = st["fit"] = False
                if need:
                    view.render(scene, fplans, sel_idx, show_all, pca, cur_status, fit)
                on_key(cv2.waitKey(1) & 0xFF)
                if frames:
                    try:
                        if cv2.getWindowProperty(WINDOW_RGB, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
                view.fig.canvas.flush_events()
    finally:
        camera.close()
        ggx.close()
        flt.close()
        if robot is not None:
            robot.close()
        with suppress(Exception):
            view.plt.close(view.fig)
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="NERO 指哪抓哪主程序（MobileSAM）")
    p.add_argument("--camera-fd", type=int, help=argparse.SUPPRESS)
    p.add_argument("--sam-model", type=Path, default=None, help="SAM 权重路径（默认优先 sam2.1_s.pt）")
    p.add_argument("--calib", type=Path, default=None)
    p.add_argument("--drop-json", type=Path, default=DROP_JSON)
    p.add_argument("--robot-python", default=NERO_ENV_PYTHON)
    p.add_argument("--approach-mm", type=float, default=APPROACH_MM)
    p.add_argument("--lift-mm", type=float, default=LIFT_MM)
    p.add_argument("--margin-mm", type=float, default=MARGIN_MM)
    p.add_argument("--motion-weight", type=float, default=MOTION_WEIGHT)
    p.add_argument("--speed", type=int, default=SPEED)
    p.add_argument("--close-mm", type=float, default=CLOSE_MM)
    p.add_argument("--force-n", type=float, default=FORCE_N)
    p.add_argument("--timeout", type=float, default=TIMEOUT_S)
    p.add_argument("--no-complete", dest="complete", action="store_false", help="关闭 2.5D 轮廓挤出补全")
    p.add_argument("--no-robot", dest="robot", action="store_false", help="纯视觉模式，不连机械臂")
    args = p.parse_args()
    camera_worker(args.camera_fd) if args.camera_fd is not None else run(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"程序停止 · {exc}") from None
