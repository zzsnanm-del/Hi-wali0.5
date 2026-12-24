"""Software inhibit and offline feedback checks. This module has no device I/O."""
from dataclasses import dataclass
from math import isfinite
from threading import RLock


@dataclass(frozen=True)
class Limits:
    feedback_timeout_s: float
    position: tuple
    speed_rad_s: float
    error_rad: float


class Inhibit:
    def __init__(self):
        self._lock = RLock()
        self._reason = None

    @property
    def reason(self):
        with self._lock:
            return self._reason

    def request(self, reason):
        with self._lock:
            if self._reason is None:
                self._reason = reason


def assess(limits, now, received, previous, current, *, status_fault=False, reference=None):
    """Evaluate position samples (source seconds, ordered joint positions)."""
    if status_fault:
        return '设备状态异常'
    if current is None or received is None or not 0 <= now - received <= limits.feedback_timeout_s:
        return '关节反馈超时'
    stamp, q = current
    if not isfinite(stamp) or len(q) != 7 or not all(map(isfinite, q)):
        return '关节反馈无效'
    if any(not lo <= value <= hi for value, (lo, hi) in zip(q, limits.position, strict=True)):
        return '关节位置超限'
    if previous is not None:
        dt = stamp - previous[0]
        if dt <= 0:
            return '关节反馈重复或倒序'
        if dt > limits.feedback_timeout_s:
            return '关节反馈间隔超时'
        if max(abs(a - b) / dt for a, b in zip(q, previous[1], strict=True)) > limits.speed_rad_s:
            return '估算关节速度超限'
    if reference is not None and max(abs(a - b) for a, b in zip(q, reference, strict=True)) > limits.error_rad:
        return '轨迹跟踪误差超限'
    return None
