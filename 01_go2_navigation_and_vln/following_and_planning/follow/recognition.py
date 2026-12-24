"""人物检测、BoT-SORT 短期跟踪、OSNet 全身+躯干双裁剪 ReID 及 3D 空间连续性门控（纯感知，无运动接口）。

核心机制：
  1. 举手触发目标锁定（raised），并检查目标未与他人严重重叠（unobstructed）；
  2. crop_pair 自动裁掉举过头顶的手臂，防止注册模板被拉扁，同时基于肩/髋关键点提取躯干裁剪，
     解决近距离画面截断腿部时的外观漂移；
  3. similarity 在双全身可见时采用 0.55*全身 + 0.45*躯干加权，截断时自动向躯干权重倾斜；
  4. Identity 维护初始锚点 + 放手后的自然站姿锚点 + 多视角特征库，降低多人交叉时的身份误切换。
"""
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from functools import wraps

MODELS = Path(__file__).resolve().parent / 'models'


def raised(k):
    # Wrist above both the shoulder line and nose, when those points are visible.
    return any(
        min(k[w, 2], k[s, 2]) > .55 and k[w, 1] < k[s, 1] and (k[0, 2] < .5 or k[w, 1] < k[0, 1])
        for s, w in [(5, 9), (6, 10)]
    )


def unobstructed(person, people):
    x, y, u, v = person['box']
    area = max(1, (u - x) * (v - y))
    for other in people:
        if other is person:
            continue
        a, b, c, d = other['box']
        overlap = max(0, min(u, c) - max(x, a)) * max(0, min(v, d) - max(y, b))
        if overlap >= .2 * area:
            return False
    return True


def crop_pair(image, box, k):
    """Return (body_crop, torso_crop, is_full_body), trimming raised arms from body_crop."""
    h_img, w_img = image.shape[:2]
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(w_img, box[2]), min(h_img, box[3])
    bw, bh = x2 - x1, y2 - y1
    if bw < 20 or bh < 64:
        return None

    sh = k[[5, 6]]
    sh = sh[sh[:, 2] >= .40]
    hp = k[[11, 12]]
    hp = hp[hp[:, 2] >= .40]
    hd = k[:5]
    hd = hd[hd[:, 2] >= .40]

    # 1. Trim raised arm above the head so hand-raise registration does not squash the body crop.
    y_top = y1
    if len(sh) and any(k[w, 2] >= .40 and k[w, 1] < sh[:, 1].min() for w in (9, 10)):
        if len(hd):
            head_y = float(hd[:, 1].min())
            neck = max(16., float(sh[:, 1].mean()) - head_y)
            est_top = int(head_y - .65 * neck)
        else:
            sh_w = abs(k[5, 0] - k[6, 0]) if (k[5, 2] >= .40 and k[6, 2] >= .40) else .35 * bw
            est_top = int(float(sh[:, 1].min()) - .85 * max(20., sh_w))
        if y2 - max(y1, est_top) >= 64:
            y_top = max(y1, est_top)

    body_h = y2 - y_top
    body_crop = image[y_top:y2, x1:x2]
    full_body = (y2 < h_img - 12) and (body_h >= 1.35 * bw)

    # 2. Keypoint-aligned torso crop (invariant to close-range leg truncation and arm swing).
    if len(sh) and len(hp):
        sy, hy = float(sh[:, 1].min()), float(hp[:, 1].max())
        th = max(24., hy - sy)
        ty1, ty2 = int(sy - .12 * th), int(hy + .12 * th)
    elif len(sh):
        sy = float(sh[:, 1].mean())
        ty1, ty2 = int(sy - .10 * body_h), int(min(y2, sy + .72 * body_h))
    else:
        ty1, ty2 = int(y_top + .14 * body_h), int(y_top + .62 * body_h)

    pts = [p[:, 0] for p in (sh, hp) if len(p)]
    if pts:
        xs = np.concatenate(pts)
        cx = .5 * (float(xs.min()) + float(xs.max()))
        span = max(float(xs.max() - xs.min()), .36 * bw)
        tx1, tx2 = int(cx - .72 * span), int(cx + .72 * span)
    else:
        tx1, tx2 = int(x1 + .12 * bw), int(x2 - .12 * bw)

    tx1, tx2 = max(x1, tx1), min(x2, tx2)
    ty1, ty2 = max(y_top, ty1), min(y2, ty2)
    torso_crop = image[ty1:ty2, tx1:tx2] if (tx2 - tx1 >= 16 and ty2 - ty1 >= 24) else body_crop
    return body_crop, torso_crop, full_body


def similarity(bank, f):
    """Compare [body(512), torso(512), full_flag(1)] descriptors; shift weight to torso when truncated."""
    if f.shape[-1] < 1025:
        return float((bank @ f).max())
    s_body = bank[:, :512] @ f[:512]
    s_torso = bank[:, 512:1024] @ f[512:1024]
    both_full = (bank[:, 1024] > .5) & (f[1024] > .5)
    fused = np.where(
        both_full,
        .55 * s_body + .45 * s_torso,
        np.maximum(.35 * s_body + .65 * s_torso, .95 * s_torso),
    )
    return float(fused.max())


class Identity:
    """Keep initial anchor + hands-down neutral anchor + diverse views + optional 3D continuity."""

    def __init__(self):
        self.anchor = self.neutral = self.track = self.pending = self.last_pos = None
        self.need_neutral = False
        self.recent = deque(maxlen=8)
        self.state = 'IDLE'

    def candidates(self, crops, clean, pick):
        """Only run OSNet on the selected track while it is unambiguous."""
        if pick is not None:
            return [pick]
        if self.anchor is None:
            return []
        if self.track in clean and self.track in crops:
            return [self.track]
        return [i for i in crops if i in clean]

    def update(self, features, clean, select=None, raised_ids=(), positions=None, stamp=None):
        positions = positions or {}
        if select in features and select in clean:
            self.__init__()
            self.anchor = features[select]
            self.need_neutral = select in raised_ids
            self.track = select
        if self.anchor is None:
            return {}

        bank = np.stack([self.anchor, *self.recent] + ([] if self.neutral is None else [self.neutral]))
        scores = {i: similarity(bank, f) for i, f in features.items()}
        # Reject impossible jumps before ranking. Missing depth gives no spatial bonus.
        dist = {}
        if self.last_pos is not None and stamp is not None:
            t, xy = self.last_pos
            dt = stamp - t
            if 0 < dt < 2.5:
                dist = {i: np.linalg.norm(p - xy) for i, p in positions.items() if p is not None}
                scores = {i: s for i, s in scores.items() if dist.get(i, 0) <= .45 + 2.8 * dt}
            elif dt < 0:
                self.last_pos = None

        i = self.track
        if i in scores and i in clean and scores[i] >= .52:
            # Only a continuously verified identity may teach the appearance gallery.
            if i not in raised_ids and dist.get(i, 0) <= .40:
                if self.need_neutral and scores[i] >= .58:
                    self.neutral, self.need_neutral = features[i], False
                elif .60 <= scores[i] < .88:
                    self.recent.append(features[i])
        else:
            self.track = None
            ids = sorted((j for j in scores if j in clean), key=scores.get, reverse=True)
            i = ids[0] if ids else None
            threshold = .58 if dist.get(i, np.inf) <= .40 else .68
            if not ids or scores[i] < threshold:
                self.state, self.pending = 'LOST', None
                return scores
            if len(ids) > 1 and scores[i] - scores[ids[1]] < .08:
                self.state, self.pending = 'REACQUIRING', None
                return scores
            if self.pending != i:
                self.state, self.pending = 'REACQUIRING', i
                return scores

        self.state, self.track, self.pending = 'TRACKING', i, None
        if stamp is not None and positions.get(i) is not None:
            self.last_pos = (float(stamp), np.asarray(positions[i], float))
        return scores


def _inference(fn):
    # Keep the geometric and identity tests independent of model runtimes.
    @wraps(fn)
    def run(*args, **kwargs):
        import torch
        with torch.inference_mode():
            return fn(*args, **kwargs)
    return run


class Recognizer:
    def __init__(self):
        import torch
        from osnet import osnet_x0_25
        from ultralytics import YOLO
        cv2.setNumThreads(2)
        self.pose = YOLO(str(MODELS / 'yolo26n-pose.pt'))
        weights = torch.load(MODELS / 'osnet_x0_25_msmt17.pth', map_location='cpu', weights_only=True)
        self.net = osnet_x0_25(num_classes=weights['classifier.weight'].shape[0], pretrained=False)
        self.net.load_state_dict(weights)
        self.net.eval().cuda().half()
        self.mean = torch.tensor([.485, .456, .406], device='cuda')
        self.std = torch.tensor([.229, .224, .225], device='cuda')
        self.reset()

    def reset(self):
        self.target = Identity()
        self.hands = {}
        self.armed = False
        if hasattr(self, 'pose') and hasattr(self.pose.predictor, 'trackers'):
            self.pose.predictor.trackers[0].reset()

    @_inference
    def embed(self, pairs):
        import torch
        crops = []
        flags = []
        for body_im, torso_im, full_flag in pairs:
            crops.append(cv2.resize(body_im, (128, 256)))
            crops.append(cv2.resize(torso_im, (128, 256)))
            flags.append(float(full_flag))
        batch = np.stack(crops)
        rgb = torch.from_numpy(batch).cuda().flip(-1).float() / 255.
        x = ((rgb - self.mean) / self.std).permute(0, 3, 1, 2).contiguous()
        f = torch.nn.functional.normalize(self.net(x.half()).float()).cpu().numpy()
        body_f, torso_f = f[0::2], f[1::2]
        flag_col = np.asarray(flags, dtype=np.float32)[:, None]
        return np.concatenate([body_f, torso_f, flag_col], axis=1)

    @_inference
    def step(self, image, command=None, locate=None):
        request = command if type(command) is int else None
        if command == 'clear':
            self.reset()
        elif command == 'hand':
            self.reset()
            self.armed = True
        r = self.pose.track(
            image, persist=True, tracker=str(MODELS / 'botsort.yaml'),
            imgsz=640, device=0, half=True, conf=.10, max_det=16, verbose=False,
        )[0].cpu()
        people, crop_pairs, hands, raised_ids = [], {}, {}, set()
        if r.boxes.is_track:
            for box, k in zip(r.boxes.data.numpy(), r.keypoints.data.numpy()):
                x, y, u, v, i = map(int, box[:5])
                if u <= x or v <= y:
                    continue
                people.append(dict(
                    id=i, box=[x, y, u, v], conf=round(float(box[5]), 3),
                    pose=np.round(k.astype(float), 3).tolist(),
                ))
                if box[5] >= .32 and v - y >= 64:
                    pair = crop_pair(image, (x, y, u, v), k)
                    if pair is None:
                        continue
                    crop_pairs[i] = pair
                    if raised(k):
                        raised_ids.add(i)
                        if self.armed:
                            hands[i] = self.hands.get(i, 0) + 1
        self.hands = hands
        if request is None and len(hands) == 1 and max(hands.values()) >= 5:
            request = next(iter(hands))
        clean = {p['id'] for p in people if p['conf'] >= .55 and unobstructed(p, people)}
        pick = request if request in crop_pairs and request in clean else None
        if pick is not None:
            self.armed = False
        rejected = request is not None and pick is None

        features, positions, stamp = {}, None, None
        ids = self.target.candidates(crop_pairs, clean, pick)
        if ids:
            features = dict(zip(ids, self.embed(crop_pairs[i] for i in ids)))
            if locate is not None:
                stamp, positions = locate([p for p in people if p['id'] in features])
        scores = self.target.update(
            features, clean, pick, raised_ids=raised_ids, positions=positions, stamp=stamp,
        )
        for p in people:
            p['similarity'] = scores.get(p['id'])
        gallery = len(self.target.recent) + int(self.target.anchor is not None) + int(self.target.neutral is not None)
        return dict(
            state=self.target.state, target_id=self.target.track, people=people,
            armed=self.armed, rejected=rejected, gallery=gallery,
        )
