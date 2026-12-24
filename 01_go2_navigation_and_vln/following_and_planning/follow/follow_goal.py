"""面向 SCAN-Planner 局部滑窗地图的人物跟随目标点生成器。

核心职责：
  给定机器狗当前机身位置 body、目标人物世界坐标 person 及 SCAN-Planner 已膨胀（r=0.25 m）的
  局部障碍栅格 cells，在 10×10 m 局部滑窗内筛选一个既保持理想跟随距离（FOLLOW=0.75 m）、
  又远离障碍物且具有滞回防抖特性的局部目标点 (goal_xy, status)。
说明：
  - status='near'   : 距离已进入 0.85 m 近区，停止继续逼近；
  - status='ready'  : 返回可用目标点（若上一目标仍安全且偏移 < 12 cm 则保持不变以防规划抖动）；
  - status='blocked': 滑窗内无安全候选点。
"""
import numpy as np

FOLLOW = 0.75     # 理想跟随距离（m）
MAX_GAP = 1.25    # 允许拉远避障的最大候选距离（m）
STEP = 0.05
CLEAR = 0.15      # 在 SCAN 已膨胀（r=0.25 m）障碍外再预留的额外安全余量（m）
MAX_RANGE = 4.30  # 限制目标落在 SCAN 10×10 m 滑动局部地图安全半径内（m）


def follow_goal(body, person, cells, previous=None):
    """计算局部跟随目标，返回 (goal_xy, status)，status ∈ {'ready', 'near', 'blocked'}。"""
    body = np.asarray(body, dtype=float)
    person = np.asarray(person, dtype=float)
    delta = person - body
    distance = float(np.linalg.norm(delta))
    # 1. 进入近区死区：停止前推，交由运动门控原地转向对齐人物
    if distance <= FOLLOW + 0.10:
        return None, 'near'

    direction = delta / distance
    ortho = np.array([-direction[1], direction[0]])

    # 2. 构造候选目标集合：远距时截断到滑窗内，近中距时在人物后方做扇形多距离采样
    if distance - FOLLOW > MAX_RANGE:
        ideal = body + MAX_RANGE * direction
        candidates = np.array([ideal, ideal + 0.25 * ortho, ideal - 0.25 * ortho])
    else:
        ideal = person - FOLLOW * direction
        angles = np.deg2rad([0, -15, 15, -30, 30, -45, 45])
        gaps = np.array([FOLLOW, 0.90, 1.05, MAX_GAP])
        rays = np.cos(angles)[:, None] * direction + np.sin(angles)[:, None] * ortho
        candidates = (person - gaps[:, None, None] * rays[None, :, :]).reshape(-1, 2)

    inside = (np.abs(candidates - body) <= 4.65).all(axis=1)
    candidates = candidates[inside]
    if not len(candidates):
        return None, 'blocked'

    # 3. 仅筛选理想点 2.5 m 邻域内障碍栅格，加速候选点到障碍最小欧氏距离计算
    cells = np.asarray(cells, dtype=float).reshape(-1, 2)
    if len(cells):
        near_mask = ((cells - ideal) ** 2).sum(axis=1) <= 6.25
        obs = cells[near_mask]
    else:
        obs = cells

    if len(obs):
        d2 = ((candidates[:, None, :] - obs[None, :, :]) ** 2).sum(axis=2)
        min_d = np.sqrt(d2.min(axis=1))
    else:
        min_d = np.full(len(candidates), 10.0)

    # 4. 综合“偏离理想点距离 + 近障惩罚”选取最优候选点
    free = min_d >= CLEAR
    if not free.any():
        if min_d.max() < 0.04:
            return None, 'blocked'
        best = candidates[min_d.argmax()]
    else:
        cost = np.linalg.norm(candidates - ideal, axis=1) + np.maximum(0.0, 0.28 - min_d)
        cost[~free] = np.inf
        best = candidates[cost.argmin()]

    # 5. 滞回防抖：上一目标仍安全且新旧差异小于 12 cm 时保持上一目标，减少重复重规划
    if previous is not None:
        prev = np.asarray(previous, dtype=float)
        prev_gap = float(np.linalg.norm(person - prev))
        prev_clear = float(np.sqrt(((obs - prev) ** 2).sum(axis=1).min())) if len(obs) else 10.0
        if (
            FOLLOW - 0.08 <= prev_gap <= MAX_GAP + 0.15
            and prev_clear >= CLEAR
            and float(np.linalg.norm(best - prev)) < 0.12
            and (np.abs(prev - body) <= 4.65).all()
        ):
            return (float(prev[0]), float(prev[1])), 'ready'

    return (float(best[0]), float(best[1])), 'ready'
