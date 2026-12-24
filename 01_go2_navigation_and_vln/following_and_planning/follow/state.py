"""Read-only Elevator-LIO /odom_corrected, indexed by acquisition time (epoch seconds)."""
from collections import deque
from contextlib import contextmanager
from threading import Condition, Event, Thread

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class Odom:
    def __init__(self, window=2.0, max_gap=0.15):
        self.window = float(window)
        self.max_gap = float(max_gap)
        self.samples = deque(maxlen=512)
        self.ready = Condition()
        self.epoch = 0
        self.last_span = None
        self.latest_t = None

    def push(self, t, xyz, xyzw):
        t = float(t)
        p, q = np.asarray(xyz, float), np.asarray(xyzw, float)
        if not (np.isfinite(t) and np.isfinite(p).all() and np.isfinite(q).all()):
            return
        norm = float(np.linalg.norm(q))
        if not .9 < norm < 1.1:
            return
        q = q / norm
        with self.ready:
            if self.samples:
                last_t, prev_p, prev_q = self.samples[-1]
                dt = t - last_t
                jumped = np.linalg.norm(p - prev_p) > .5 or abs(float(q @ prev_q)) < .9
                if dt == 0.0 and not jumped:
                    return
                if dt < 0.0 or dt >= .5 or jumped:
                    self.samples.clear()
                    self.epoch += 1
            self.samples.append((t, p, q))
            self.latest_t = t
            cutoff = t - self.window
            while self.samples[0][0] < cutoff:
                self.samples.popleft()
            self.ready.notify_all()

    def at(self, t, timeout=.12):
        """Return (epoch, T_odom_lio_from_base) without extrapolation."""
        t = float(t)
        if not np.isfinite(t):
            return None
        with self.ready:
            if not self.ready.wait_for(lambda: bool(self.samples) and self.samples[-1][0] >= t, timeout):
                return None
            epoch = self.epoch
            right = None
            for b in reversed(self.samples):
                if b[0] == t:
                    self.last_span = 0.0
                    return epoch, transform(b[1], Rotation.from_quat(b[2]))
                if b[0] < t:
                    a = b
                    break
                right = b
            else:
                return None
        if right is None:
            return None
        dt = right[0] - a[0]
        if dt > self.max_gap:
            return None
        self.last_span = dt
        u = (t - a[0]) / dt
        rot = Slerp([0.0, 1.0], Rotation.from_quat([a[2], right[2]]))(u)
        return epoch, transform(a[1] + u * (right[1] - a[1]), rot)

    def receive(self, msg):
        if (msg.header.frame_id, msg.child_frame_id) != ('odom_lio', 'base_link'):
            return
        stamp, pose = msg.header.stamp, msg.pose.pose
        p, q = pose.position, pose.orientation
        self.push(stamp.sec + stamp.nanosec * 1e-9, [p.x, p.y, p.z], [q.x, q.y, q.z, q.w])


def transform(p, rot):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot.as_matrix(), p
    return T


@contextmanager
def lio():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    odom, stop = Odom(), Event()
    owns_rclpy = not rclpy.ok()
    if owns_rclpy:
        rclpy.init(args=[])
    node = rclpy.create_node('follow_footprints', enable_rosout=False)
    qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=64,
        reliability=ReliabilityPolicy.RELIABLE,
    )
    node.create_subscription(Odometry, '/odom_corrected', odom.receive, qos)

    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def collect():
        while not stop.is_set() and rclpy.ok():
            try:
                executor.spin_once(timeout_sec=.05)
            except Exception:
                if stop.is_set() or not rclpy.ok():
                    break
                raise

    thread = Thread(target=collect, daemon=True)
    thread.start()
    try:
        yield odom
    finally:
        stop.set()
        thread.join(timeout=1.0)
        try:
            executor.shutdown()
            node.destroy_node()
        except Exception:
            pass
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()
