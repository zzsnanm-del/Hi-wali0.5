"""Go2 跟随运动安全门控与高层速度桥接（订阅 /lf/sportmodestate，发布 /api/sport/request）。

核心安全设计：
  1. 绝不下发 StandUp / StandDown 姿态指令，仅在检测到机身处于站立高度（>= 0.20 m）且
     SportModeState 处于允许模式时才放行速度，否则立即急停并自动解除使能（should_disarm=True）；
  2. 消费 SCAN-Planner 的 B-Spline 闭环速度（超时阈值 0.35 s）并执行机身三轴速度限幅；
  3. 当进入 0.75 m 近区或规划器空闲但目标实时可见时，执行原地偏航对齐（死区 ±12°）以保持目标居中。
"""
import json
import math
import time
from threading import Event, Lock, Thread

API_MOVE = 1008
API_STOP = 1003

MAX_VX = 0.50         # 前向最大线速度（m/s）
MIN_VX = -0.15        # 后退最大线速度（m/s）
MAX_VY = 0.25         # 横移最大线速度（m/s）
MAX_WZ = 0.80         # 最大偏航角速度（rad/s）
MIN_STAND_HEIGHT = 0.20  # 站立门控最低机身高度（m），防止趴姿误走
ALLOWED_MODES = (0, 1, 3)


def clamp(val, lo, hi):
    return max(lo, min(hi, float(val)))


def wrap_angle(rad):
    return math.atan2(math.sin(rad), math.cos(rad))


def compute_command(
    enabled,
    standing,
    scan_cmd,
    scan_cmd_age,
    hold,
    live,
    body,
    goal_xy,
):
    """Pure control decision function returning (vx, vy, wz, mode_str, should_disarm)."""
    if not enabled:
        return 0.0, 0.0, 0.0, 'off', False
    if not standing:
        return 0.0, 0.0, 0.0, 'not_standing', True

    # 1. Active SCAN B-spline velocity when not inside the 0.75m near zone
    if hold != 'near' and scan_cmd is not None and scan_cmd_age is not None and scan_cmd_age <= 0.35:
        vx, vy, wz = scan_cmd
        if all(math.isfinite(v) for v in (vx, vy, wz)):
            vx_c = clamp(vx, MIN_VX, MAX_VX)
            vy_c = clamp(vy, -MAX_VY, MAX_VY)
            wz_c = clamp(wz, -MAX_WZ, MAX_WZ)
            if abs(vx_c) > 0.01 or abs(vy_c) > 0.01 or abs(wz_c) > 0.02:
                return vx_c, vy_c, wz_c, 'following', False

    # 2. Near-range / idle-planner in-place yaw alignment to keep live target centered in camera
    if live and body is not None and goal_xy is not None:
        bx, by, _, yaw = body
        gx, gy = goal_xy
        if math.hypot(gx - bx, gy - by) > 0.25:
            err = wrap_angle(math.atan2(gy - by, gx - bx) - yaw)
            if abs(err) > 0.21:  # ~12 deg deadband
                wz_turn = clamp(1.1 * err, -0.60, 0.60)
                return 0.0, 0.0, wz_turn, 'turning', False

    return 0.0, 0.0, 0.0, ('near' if hold == 'near' else 'standby'), False


class MotionGate:
    """Thread-safe ROS 2 bridge to Go2 /api/sport/request. Never sends StandUp/StandDown."""

    def __init__(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from unitree_api.msg import Request
        from unitree_go.msg import SportModeState

        self._rclpy = rclpy
        self._Request = Request
        self._lock = Lock()
        self._stop_evt = Event()

        self.enabled = False
        self.notice = ''
        self._req_id = int(time.time() * 1000) & 0x7FFFFFFF
        self._was_moving = False

        self._robot_t = 0.0
        self._body_height = 0.0
        self._sport_mode = -1

        self._scan_cmd = (0.0, 0.0, 0.0)
        self._scan_t = 0.0
        self._hold = None
        self._live = False
        self._body = None
        self._goal_xy = None
        self._last_out = (0.0, 0.0, 0.0, 'off')

        self._node = rclpy.create_node('follow_motion_gate', enable_rosout=False)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._pub = self._node.create_publisher(Request, '/api/sport/request', 10)
        self._node.create_subscription(SportModeState, '/lf/sportmodestate', self._on_sport, 10)
        self._node.create_timer(0.05, self._tick)

        self._thread = Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        while not self._stop_evt.is_set() and self._rclpy.ok():
            try:
                self._executor.spin_once(timeout_sec=0.04)
            except Exception:
                if self._stop_evt.is_set() or not self._rclpy.ok():
                    break

    def _on_sport(self, msg):
        with self._lock:
            self._robot_t = time.monotonic()
            self._body_height = float(msg.body_height)
            self._sport_mode = int(msg.mode)

    def _standing_unlocked(self, now):
        return (
            self._robot_t > 0.0
            and (now - self._robot_t) <= 0.60
            and self._body_height >= MIN_STAND_HEIGHT
            and self._sport_mode in ALLOWED_MODES
        )

    def _publish_move(self, vx, vy, wz):
        req = self._Request()
        req.header.identity.id = self._req_id
        req.header.identity.api_id = API_MOVE
        req.parameter = json.dumps({'x': round(vx, 4), 'y': round(vy, 4), 'z': round(wz, 4)})
        self._req_id += 1
        self._pub.publish(req)

    def _publish_stop(self, repeat=1):
        for _ in range(repeat):
            req = self._Request()
            req.header.identity.id = self._req_id
            req.header.identity.api_id = API_STOP
            self._req_id += 1
            self._pub.publish(req)

    def set_enabled(self, want_enable):
        now = time.monotonic()
        with self._lock:
            if not want_enable:
                was_en = self.enabled
                self.enabled = False
                self.notice = ''
                self._last_out = (0.0, 0.0, 0.0, 'off')
                if was_en or self._was_moving:
                    self._publish_stop(repeat=2)
                    self._was_moving = False
                return False

            if not self._standing_unlocked(now):
                self.enabled = False
                h_txt = f'{self._body_height:.2f}m' if self._robot_t > 0 else '未知'
                self.notice = f'未站立，拒绝启动运动 (高度 {h_txt})'
                return False

            self.enabled = True
            self.notice = ''
            self._publish_stop(repeat=1)
            self._was_moving = False
            return True

    def update_scan_cmd(self, vx, vy, wz):
        with self._lock:
            self._scan_cmd = (float(vx), float(vy), float(wz))
            self._scan_t = time.monotonic()

    def update_target(self, live, body, goal_xy, hold):
        with self._lock:
            self._live = bool(live)
            self._body = body
            self._goal_xy = goal_xy
            self._hold = hold

    def emergency_stop(self, reason=''):
        with self._lock:
            was = self.enabled or self._was_moving
            self.enabled = False
            if reason:
                self.notice = reason
            self._scan_cmd = (0.0, 0.0, 0.0)
            self._last_out = (0.0, 0.0, 0.0, 'off')
            self._was_moving = False
            if was:
                self._publish_stop(repeat=3)

    def _tick(self):
        now = time.monotonic()
        with self._lock:
            standing = self._standing_unlocked(now)
            cmd_age = (now - self._scan_t) if self._scan_t > 0 else None
            vx, vy, wz, mode_str, disarm = compute_command(
                self.enabled,
                standing,
                self._scan_cmd,
                cmd_age,
                self._hold,
                self._live,
                self._body,
                self._goal_xy,
            )
            if disarm:
                self.enabled = False
                self.notice = '检测到非站立或状态超时，已自动急停'
                self._publish_stop(repeat=3)
                self._was_moving = False
                self._last_out = (0.0, 0.0, 0.0, 'off')
                return

            if not self.enabled:
                if self._was_moving:
                    self._publish_stop(repeat=2)
                    self._was_moving = False
                self._last_out = (0.0, 0.0, 0.0, 'off')
                return

            moving = (abs(vx) > 0.0 or abs(vy) > 0.0 or abs(wz) > 0.0)
            if moving:
                self._publish_move(vx, vy, wz)
                self._was_moving = True
            elif self._was_moving:
                self._publish_stop(repeat=2)
                self._was_moving = False
            self._last_out = (round(vx, 2), round(vy, 2), round(wz, 2), mode_str)

    def snapshot(self):
        now = time.monotonic()
        with self._lock:
            standing = self._standing_unlocked(now)
            vx, vy, wz, mode_str = self._last_out
            return dict(
                enabled=self.enabled,
                standing=standing,
                height=round(self._body_height, 2) if self._robot_t > 0 else None,
                cmd=[vx, vy, wz],
                mode=mode_str,
                notice=self.notice,
            )

    def close(self):
        self.emergency_stop()
        self._stop_evt.set()
        self._thread.join(timeout=1.0)
        try:
            self._executor.shutdown()
            self._node.destroy_node()
        except Exception:
            pass
