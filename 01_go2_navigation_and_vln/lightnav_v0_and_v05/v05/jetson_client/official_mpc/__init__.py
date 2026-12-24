"""官方 MPC 调度器（上游 mpc.py 原样保留，不随本归档重复分发）。
修复：
1. 正常新帧刷新轨迹时不再递增 _generation 作废正在求解的 IPOPT 结果；
2. 单帧 missing_state 不清空旧轨迹急刹，仅在 wait 或轨迹超过 1.2s 过期时停车；
3. 以 20 Hz 稳定保活下发最新有效 (v, w)，避免 Go2 SportClient 超时顿步。

Provenance: recovered verbatim from historical session archived (2026-12-17 Jetson ~/robot_ws/lightnav-0.5/official_mpc/__init__.py).
Upstream dependency (unmodified, not bundled):
  LightNav-0.5 (commit 182f5b0e, mujoco_demo/vln_mujoco/mpc.py)
  SHA-256: c717ae8f68f8134aa20fef82cbc02a58d510266c2428fbac96a24f85eccf54df
"""
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic_ns

from adapter import MotorBridge

sys.path.insert(0, str(Path(__file__).with_name(".deps")))
try:
    from .mpc import CONTROL_RATE_HZ, ODOM_TIMEOUT_S, MpcTracker, project_body_to_world
finally:
    sys.path.pop(0)

KEEPALIVE_HZ = 20.0
PATH_TTL_NS = 1_200_000_000  # 轨迹最大有效时长 1.2 秒


@contextmanager
def controller(buf, on_command=None, dry_run=False):
    motor = MotorBridge(dry_run=dry_run)
    mpc = MpcTracker(v_max=0.5, w_max=1.0)
    lock, stop = Lock(), Event()
    seq = None
    last_cmd = None
    path_deadline_ns = 0

    def clear():
        nonlocal seq, last_cmd, path_deadline_ns
        output = motor.stop()
        err = mpc.error or motor.last_error
        if on_command:
            on_command(seq, None, output, err)
        mpc.reset()
        seq = None
        last_cmd = None
        path_deadline_ns = 0

    def update(frame_seq, points, capture_pose, capture_mono_ns=0):
        nonlocal seq, path_deadline_ns
        with lock:
            if points is None:
                clear()
                return
            if not points or capture_pose is None:
                # 单帧缺失里程计：保持上一帧仍在有效期内的轨迹，不急刹
                return
            # 直接刷新世界系轨迹，不递增 _generation，避免 6.5Hz 新帧反复作废正在求解的 IPOPT
            mpc._trajectory = project_body_to_world(points, capture_pose)
            mpc.error = ""
            seq = frame_seq
            base_ns = capture_mono_ns or monotonic_ns()
            path_deadline_ns = max(path_deadline_ns, base_ns + PATH_TTL_NS)

    def loop():
        solve_tick = 0
        send_tick = 0
        nonlocal last_cmd
        while not stop.wait(0.005):
            with lock:
                now = monotonic_ns()
                command = mpc.poll()
                if seq is None:
                    continue
                if path_deadline_ns and now >= path_deadline_ns:
                    clear()
                    continue
                with buf.lock:
                    odom = buf.odom[-1] if buf.odom else None
                if not odom or not 0 <= now - odom.mono_ns <= ODOM_TIMEOUT_S * 1e9:
                    continue
                if command is not None:
                    last_cmd = command
                    output = motor.follow(*last_cmd)
                    send_tick = now + round(1e9 / KEEPALIVE_HZ)
                    if on_command:
                        on_command(seq, last_cmd, output, mpc.error or motor.last_error)
                elif last_cmd is not None and now >= send_tick:
                    # 20 Hz 保活刷新最新有效指令给 Go2 SportClient
                    motor.follow(*last_cmd)
                    send_tick = now + round(1e9 / KEEPALIVE_HZ)
                if now >= solve_tick:
                    solve_tick = now + round(1e9 / CONTROL_RATE_HZ)
                    mpc.submit(odom.pose)

    worker = Thread(target=loop, daemon=True)
    worker.start()
    try:
        yield update
    finally:
        stop.set()
        worker.join(timeout=3)
        motor.close()
        if sys.version_info < (3, 9):
            mpc._pool.shutdown(wait=True)
        else:
            mpc.close()
