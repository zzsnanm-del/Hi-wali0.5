"""只读 Go2 状态。先加载机载 ROS 2 环境，再执行 ROS_DOMAIN_ID=0 python3 -B state.py。

Provenance: recovered verbatim from historical session archived (2026-12-17 Jetson ~/robot_ws/lightnav-0.5/state.py).
"""
from bisect import bisect_left
from collections import deque
from contextlib import contextmanager, ExitStack
from math import atan2, isfinite
from threading import Event, Lock, Thread
from time import monotonic_ns, sleep, time_ns
from typing import NamedTuple

from transform import wrap

MS = 1_000_000


class Odom(NamedTuple):
    mono_ns: int
    stamp_ns: int
    pose: tuple       # odom 系 x, y, yaw
    twist: tuple      # base_footprint / base_link 系 vx, vy, wz


class Imu(NamedTuple):
    mono_ns: int      # Jetson 回调时刻，包含传输延迟
    stamp_ns: int     # Go2 原始时钟，不能直接和相机相减
    rpy: tuple
    gyro: tuple
    accel: tuple
    error_code: int   # SportModeState 原始状态码


def stamp_ns(s):
    return s.sec * 1_000_000_000 + s.nanosec


class StateBuffer:
    def __init__(self, odom_topic="/odom"):
        self.odom_topic = odom_topic
        self.odom = deque(maxlen=200)
        self.imu = deque(maxlen=1500)
        self.lock = Lock()

    def on_odom(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        # 原生 Go2 与 Jetson 时钟不同。与 IMU 一样按本机接收时刻近似对齐，保留原始戳。
        native = self.odom_topic == "/utlidar/robot_odom"
        delay = 0 if native else time_ns() - stamp
        t = monotonic_ns() - delay
        if stamp <= 0 or not -2 * MS <= delay <= 100 * MS:
            return
        if msg.header.frame_id != "odom" or msg.child_frame_id != ("base_link" if native else "base_footprint"):
            return
        p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        if not 0.9 < q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w < 1.1:
            return
        yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pose, twist = (p.x, p.y, yaw), (v.linear.x, v.linear.y, v.angular.z)
        if all(map(isfinite, pose + twist)):
            with self.lock:
                if not self.odom or (t > self.odom[-1].mono_ns and stamp > self.odom[-1].stamp_ns):
                    self.odom.append(Odom(t, stamp, pose, twist))

    def on_imu(self, msg):
        t, stamp, i = monotonic_ns(), stamp_ns(msg.stamp), msg.imu_state
        rpy, gyro, accel = (tuple(map(float, a)) for a in (i.rpy, i.gyroscope, i.accelerometer))
        if stamp <= 0 or not all(map(isfinite, rpy + gyro + accel)):
            return
        with self.lock:
            if self.imu and stamp < self.imu[-1].stamp_ns:
                self.imu.clear()  # Go2 时钟回退，隔开两段历史
            if not self.imu or stamp != self.imu[-1].stamp_ns:
                self.imu.append(Imu(t, stamp, rpy, gyro, accel, msg.error_code))

    def wait_at(self, t):
        """等里程计覆盖回包时刻，最多等 50 ms，禁止外推。"""
        deadline = t + 50 * MS
        while True:
            sample = self.at(t)
            if sample is not None or monotonic_ns() >= deadline:
                return sample
            sleep(0.002)

    def at(self, t):
        """给定 Jetson 单调纳秒，返回插值位姿、最近 IMU。缺数据或跨度过大返回 None。"""
        with self.lock:
            j = bisect_left(self.odom, (t,))
            k = bisect_left(self.imu, (t,))
            if not self.odom or not self.imu or j == len(self.odom) or k == len(self.imu):
                return None
            if t < self.odom[0].mono_ns or t < self.imu[0].mono_ns:
                return None
            a, b = self.odom[max(0, j - 1)], self.odom[j]
            imu = min(self.imu[max(0, k - 1)], self.imu[k], key=lambda i: abs(i.mono_ns - t))
        if abs(imu.mono_ns - t) > 12 * MS:
            return None
        if t == b.mono_ns:
            return b.pose, imu
        gap = b.mono_ns - a.mono_ns
        if gap > 60 * MS:
            return None
        u = (t - a.mono_ns) / gap
        x, y, yaw = a.pose
        X, Y, Yaw = b.pose
        return (x + u * (X - x), y + u * (Y - y), wrap(yaw + u * wrap(Yaw - yaw))), imu


@contextmanager
def states(odom_topic="/odom"):
    """独立 ROS 上下文，退出 with 时停止订阅并回收线程。"""
    from nav_msgs.msg import Odometry
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from unitree_go.msg import SportModeState

    buf, stop = StateBuffer(odom_topic), Event()
    with ExitStack() as cleanup:
        ctx = Context()
        ctx.init(args=[], initialize_logging=False)
        cleanup.callback(ctx.shutdown)
        node = Node("ln05_state", context=ctx, enable_rosout=False, start_parameter_services=False)
        cleanup.callback(node.destroy_node)
        qos = QoSProfile(depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(Odometry, odom_topic, buf.on_odom, qos)
        node.create_subscription(SportModeState, "/sportmodestate", buf.on_imu, qos)
        executor = SingleThreadedExecutor(context=ctx)
        cleanup.callback(executor.shutdown)
        executor.add_node(node)

        def read():
            while not stop.is_set():
                executor.spin_once(timeout_sec=0.05)

        thread = Thread(target=read)
        thread.start()
        cleanup.callback(thread.join)
        cleanup.callback(stop.set)
        yield buf


if __name__ == "__main__":
    with states() as buf:
        for _ in range(10):
            sleep(1)
            t = monotonic_ns() - 50 * MS
            sample = buf.at(t)
            if not sample:
                print("无法对齐", len(buf.odom), len(buf.imu), flush=True)
                continue
            pose, imu = sample
            print(f"pose={pose} err={imu.error_code}", flush=True)
