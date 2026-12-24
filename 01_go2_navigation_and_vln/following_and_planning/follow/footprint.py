"""基于对齐 RGB-D 与机载里程计的人物三维定位及单目标足迹（goal_footprint）维护模块（无运动输出）。

坐标变换链路：
  1. sample_torso_depth : 利用姿态关键点优先锁定骨盆/肩部躯干中心区域采样有效深度，抑制背景穿透；
  2. backproject_optical: 按 640×480 相机内参将 (u, v, z) 反投影到相机光学坐标系；
  3. optical_to_cam_ros : 光学系 (右-下-前) → ROS 相机系 (前-左-上)；
  4. pixel_depth_to_odom: 经 T_base_from_camera（标定外参）与 T_odom_from_base（LIO/odom 位姿）
                          映射为世界 odom 坐标系下的三维人物位置。
"""
import argparse
import json
import signal
import time
from collections import deque, namedtuple
from pathlib import Path
from threading import Event, Thread, Condition

import numpy as np

ROOT = Path(__file__).resolve().parent
CALIB = ROOT.parent / 'lightnav-0.5/calibration/d435i_body/camera_to_body.json'

GoalFootprint = namedtuple('GoalFootprint', ('t', 'x', 'y'))


def load_calibration(path=CALIB):
    data = json.loads(Path(path).read_text())
    intr = data['intrinsics_640x480']
    T_base_cam = np.asarray(data['T_base_from_camera'], dtype=float)
    if T_base_cam.shape != (4, 4):
        raise ValueError('T_base_from_camera must be 4x4')
    return data['serial_number'], intr, T_base_cam


def backproject_optical(u, v, z, intr):
    z = float(z)
    xc = (float(u) - float(intr['ppx'])) * z / float(intr['fx'])
    yc = (float(v) - float(intr['ppy'])) * z / float(intr['fy'])
    return np.array([xc, yc, z], dtype=float)


def optical_to_cam_ros(p_opt):
    xc, yc, zc = float(p_opt[0]), float(p_opt[1]), float(p_opt[2])
    return np.array([zc, -xc, -yc], dtype=float)


def transform_point(T, p):
    return T[:3, :3] @ p + T[:3, 3]


def pixel_depth_to_odom(u, v, z, intr, T_base_cam, T_odom_base):
    p_opt = backproject_optical(u, v, z, intr)
    p_cam = optical_to_cam_ros(p_opt)
    p_base = transform_point(T_base_cam, p_cam)
    p_odom = transform_point(T_odom_base, p_base)
    return p_opt, p_cam, p_base, p_odom


def sample_torso_depth(person, depth_raw, depth_scale, min_z=0.25, max_z=8.0):
    h_img, w_img = depth_raw.shape[:2]
    x1, y1, x2, y2 = person['box']
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w_img, int(x2)), min(h_img, int(y2))
    bw, bh = x2 - x1, y2 - y1
    if bw < 16 or bh < 32:
        return None

    ix1 = x1 + max(2, int(0.18 * bw))
    ix2 = x2 - max(2, int(0.18 * bw))
    iy1 = y1 + max(3, int(0.10 * bh))
    iy2 = y2 - max(3, int(0.10 * bh))
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        return None

    pose = person.get('pose')
    kp = np.asarray(pose, dtype=float) if pose is not None else np.zeros((0, 3))

    def vis(idx):
        if kp.shape != (17, 3) or kp[idx, 2] < 0.45:
            return False
        px, py = kp[idx, 0], kp[idx, 1]
        return (x1 - 0.1 * bw <= px <= x2 + 0.1 * bw) and (y1 - 0.1 * bh <= py <= y2 + 0.1 * bh)

    has_lh, has_rh = vis(11), vis(12)
    has_ls, has_rs = vis(5), vis(6)

    if has_lh and has_rh:
        pelvis = 0.5 * (kp[11, :2] + kp[12, :2])
        hip_w = abs(kp[11, 0] - kp[12, 0])
        if has_ls and has_rs:
            sh = 0.5 * (kp[5, :2] + kp[6, :2])
            u_c = 0.75 * pelvis[0] + 0.25 * sh[0]
            v_c = 0.70 * pelvis[1] + 0.30 * sh[1]
            torso_w = max(hip_w, abs(kp[5, 0] - kp[6, 0]))
            torso_h = abs(pelvis[1] - sh[1])
        elif has_ls or has_rs:
            s = kp[5, :2] if has_ls else kp[6, :2]
            u_c = pelvis[0]
            v_c = 0.70 * pelvis[1] + 0.30 * s[1]
            torso_w = max(hip_w, 0.35 * bw)
            torso_h = abs(pelvis[1] - s[1])
        else:
            u_c = pelvis[0]
            v_c = pelvis[1] - 0.08 * bh
            torso_w = max(hip_w, 0.35 * bw)
            torso_h = 0.35 * bh
        rx = int(np.clip(0.28 * torso_w, 5, 16))
        ry = int(np.clip(0.20 * max(torso_h, 24.0), 5, 16))
    elif has_ls and has_rs:
        sh = 0.5 * (kp[5, :2] + kp[6, :2])
        sh_w = abs(kp[5, 0] - kp[6, 0])
        if has_lh or has_rh:
            h_pt = kp[11, :2] if has_lh else kp[12, :2]
            u_c = sh[0]
            v_c = 0.55 * h_pt[1] + 0.45 * sh[1]
            torso_h = abs(h_pt[1] - sh[1])
        else:
            u_c = sh[0]
            v_c = sh[1] + max(0.35 * sh_w, 0.15 * bh)
            torso_h = max(0.70 * sh_w, 0.28 * bh)
        rx = int(np.clip(0.26 * max(sh_w, 20.0), 5, 16))
        ry = int(np.clip(0.20 * max(torso_h, 24.0), 5, 16))
    elif person.get('conf', 0.0) >= 0.55 and bw >= 28 and bh >= 64:
        u_c = 0.5 * (x1 + x2)
        v_c = y1 + 0.42 * bh
        rx = int(np.clip(0.14 * bw, 4, 14))
        ry = int(np.clip(0.10 * bh, 4, 14))
    else:
        return None

    uc_i, vc_i = int(round(u_c)), int(round(v_c))
    rx0, rx1 = max(ix1, uc_i - rx), min(ix2, uc_i + rx + 1)
    ry0, ry1 = max(iy1, vc_i - ry), min(iy2, vc_i + ry + 1)
    if rx1 - rx0 < 4 or ry1 - ry0 < 4:
        return None

    patch = depth_raw[ry0:ry1, rx0:rx1].astype(np.float32) * float(depth_scale)
    # Anchor depth on the torso center, even if most of the outer patch is wall.
    h, w = patch.shape
    core = patch[h//3:h-h//3, w//3:w-w//3]
    seed = core[(core >= min_z) & (core <= max_z)]
    if seed.size < max(3, core.size * .4):
        return None
    z0 = np.median(seed)
    tol = max(.15, .08 * z0)
    valid = patch[(patch >= min_z) & (patch <= max_z)]
    inliers = valid[np.abs(valid - z0) <= tol]
    if inliers.size < max(6, .10 * patch.size) or np.count_nonzero(valid < z0 - tol) > .25 * valid.size:
        return None
    z = float(np.median(inliers))
    return 0.5 * (rx0 + rx1 - 1), 0.5 * (ry0 + ry1 - 1), z


def localize_target(result, depth_raw, depth_scale, intr, T_base_cam, pose):
    if pose is None or result.get('state') != 'TRACKING' or result.get('target_id') is None:
        return None
    tid = result['target_id']
    target = next((p for p in result.get('people', ()) if p['id'] == tid), None)
    if target is None:
        return None
    sample = sample_torso_depth(target, depth_raw, depth_scale)
    if sample is None:
        return None
    u, v, z = sample
    _, T_odom_base = pose
    _, p_cam, p_base, p_odom = pixel_depth_to_odom(u, v, z, intr, T_base_cam, T_odom_base)
    return dict(
        u=u,
        v=v,
        depth=z,
        distance=float(np.linalg.norm(p_base[:2])),
        p_cam=p_cam,
        p_base=p_base,
        p_odom=p_odom,
        xy=(float(p_odom[0]), float(p_odom[1])),
    )


def identity_token(recognizer):
    anchor = getattr(recognizer.target, 'anchor', None)
    return anchor.tobytes() if anchor is not None else None


class Footprint:
    """Maintain a single goal_footprint in odom_lio: live when seen, frozen at last seen when lost."""

    def __init__(self, deadband=0.05, max_speed=3.0, jump_slack=0.25, gap_reset=1.2):
        self.deadband = deadband
        self.max_speed = max_speed
        self.jump_slack = jump_slack
        self.gap_reset = gap_reset
        self._odom_epoch = None
        self.clear()

    def clear(self):
        self.goal_footprint = None
        self.live = False
        self._target_token = None

    def update(self, state, t=None, xy=None, odom_epoch=None, target_token=None):
        """Only accepted observations refresh t. A frozen goal retains its last valid time."""
        if odom_epoch is not None:
            if self._odom_epoch is not None and odom_epoch != self._odom_epoch:
                self.clear()
            self._odom_epoch = odom_epoch
        if state == 'IDLE':
            self.clear()
            return None
        if target_token is not None:
            if self._target_token is not None and target_token != self._target_token:
                self.clear()
            self._target_token = target_token

        self.live = False
        prev = self.goal_footprint
        if state != 'TRACKING' or t is None or xy is None:
            return prev
        x, y = xy
        if not np.isfinite((t, x, y)).all():
            return prev

        if prev is not None:
            dt = t - prev.t
            step = np.hypot(x - prev.x, y - prev.y)
            if dt <= 0 or (dt < self.gap_reset and step > self.jump_slack + self.max_speed * dt):
                return prev
            # Suppress small position changes, never a fresh observation time.
            if step < self.deadband:
                x, y = prev.x, prev.y

        self.goal_footprint = GoalFootprint(t, x, y)
        self.live = True
        return self.goal_footprint


def load_model():
    from recognition import Recognizer
    model = Recognizer()
    z = np.zeros((480, 640, 3), np.uint8)
    model.step(z)
    z_crop = np.zeros((128, 64, 3), np.uint8)
    model.embed([(z_crop, z_crop, True)])
    return model


def frames(model, running, commands=None, on_rgb=None):
    """One synchronized RGB-D/odom pipeline shared by the CLI and WebSocket."""
    import pyrealsense2 as rs
    from state import lio

    serial, intr, extrinsic = load_calibration()
    cfg = rs.config()
    cfg.enable_device(serial)
    for stream, fmt in [(rs.stream.color, rs.format.bgr8), (rs.stream.depth, rs.format.z16)]:
        cfg.enable_stream(stream, intr['width'], intr['height'], fmt, 30)
    camera = rs.pipeline()
    align = rs.align(rs.stream.color)
    model.reset()
    model.pose.predictor.trackers[0].reset()
    model.armed = True
    footprint = Footprint()
    times = deque(maxlen=30)
    dropped = queries = hits = 0
    rec_epoch = None
    # The reader overwrites one synchronized pair. Inference never drains a backlog.
    slot, ready, stop = deque(maxlen=1), Condition(), Event()
    def capture():
        try:
            while not stop.is_set():
                pair = camera.wait_for_frames(3000)
                with ready:
                    slot.append(pair)
                    ready.notify()
                if on_rgb and pair.get_color_frame():
                    on_rgb(pair.get_color_frame())
        except Exception as exc:
            with ready:
                slot.append(exc)
                ready.notify()

    with lio() as odom:
        profile = camera.start(cfg)
        reader = Thread(target=capture)
        reader.start()
        try:
            scale = profile.get_device().first_depth_sensor().get_depth_scale()
            while running():
                with ready:
                    if not ready.wait_for(lambda: slot, .2):
                        continue
                    pair = slot.pop()
                if isinstance(pair, Exception):
                    raise pair
                color, depth = pair.get_color_frame(), pair.get_depth_frame()
                if not color or not depth:
                    continue
                tc, td = color.get_timestamp() / 1000, depth.get_timestamp() / 1000
                if abs(tc-td) > .020 or any(f.get_frame_timestamp_domain() != rs.timestamp_domain.global_time
                                            for f in (color, depth)):
                    dropped += 1
                    continue
                start = time.monotonic()
                aligned = align.process(pair)
                cf, df = aligned.get_color_frame(), aligned.get_depth_frame()
                if not cf or not df:
                    continue
                image = np.asanyarray(cf.get_data())
                try:
                    command = commands.popleft() if commands is not None else None
                except IndexError:
                    command = None
                depth_arr = np.asanyarray(df.get_data())
                pose = None
                queried = False
                located = {}

                def locate(people):
                    nonlocal pose, queried, rec_epoch
                    pose = odom.at(tc)
                    queried = True
                    cur_ep = pose[0] if pose else odom.epoch
                    if rec_epoch is not None and cur_ep != rec_epoch:
                        model.target.last_pos = None
                    rec_epoch = cur_ep
                    if pose is None:
                        return tc, {}
                    _, T_odom_base = pose
                    pos_map = {}
                    for person in people:
                        sample = sample_torso_depth(person, depth_arr, scale)
                        if sample is None:
                            continue
                        u, v, z = sample
                        _, p_cam, p_base, p_odom = pixel_depth_to_odom(u, v, z, intr, extrinsic, T_odom_base)
                        xy = (float(p_odom[0]), float(p_odom[1]))
                        located[person['id']] = dict(
                            u=u, v=v, depth=z,
                            distance=float(np.linalg.norm(p_base[:2])),
                            p_cam=p_cam, p_base=p_base, p_odom=p_odom, xy=xy,
                        )
                        pos_map[person['id']] = xy
                    return tc, pos_map

                result = model.step(image, command, locate=locate)
                if not queried:
                    pose = odom.at(tc)
                epoch = pose[0] if pose else odom.epoch
                if rec_epoch is not None and epoch != rec_epoch:
                    model.target.last_pos = None
                rec_epoch = epoch
                tid = result.get('target_id') if result.get('state') == 'TRACKING' else None
                obs = located.get(tid) if tid is not None else None
                goal = footprint.update(result['state'], tc, obs['xy'] if obs else None,
                                        epoch, identity_token(model))
                body = None
                if pose:
                    T = pose[1]
                    body = [T[0,3], T[1,3], T[2,3], np.arctan2(T[1,0], T[0,0])]
                times.append(time.monotonic())
                queries += 1
                hits += int(pose is not None)
                result.update(frame=cf.get_frame_number(), stamp=tc, body=body, epoch=epoch,
                              goal=goal, live=footprint.live, drop=dropped, sync=[hits,queries],
                              rgb_d_ms=round(1000*(tc-td),2),
                              span_ms=round(1000*odom.last_span,2) if pose else None,
                              pixel=[obs['u'],obs['v']] if footprint.live else None,
                              distance=obs['distance'] if footprint.live else None,
                              fps=round((len(times)-1)/max(.001,times[-1]-times[0]),1),
                              inference_ms=round(1000*(times[-1]-start)))
                yield image, result
        finally:
            stop.set()
            reader.join()
            camera.stop()
            model.reset()


def main(on_goal=None):
    parser = argparse.ArgumentParser(description='Go2 goal_footprint generator')
    parser.add_argument('--seconds', type=float, default=0)
    parser.add_argument('--log-interval', type=float, default=1.)
    args = parser.parse_args()
    model = load_model()
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    start = time.monotonic()
    def running():
        return not stop.is_set() and (not args.seconds or time.monotonic()-start < args.seconds)
    last, logged = None, 0
    for _, f in frames(model, running):
        if on_goal:
            on_goal(f['goal'] if f['live'] else None)
        status = f['state'], f['target_id'], f['live']
        now = time.monotonic()
        if status != last or now-logged >= args.log_interval:
            print(f"{now-start:.1f}s {status} fps={f['fps']} goal_footprint={f['goal']} "
                  f"dist={f['distance']} sync={f['sync']} odom_dt={f['span_ms']}ms drop={f['drop']}")
            last, logged = status, now


if __name__ == '__main__':
    main()
