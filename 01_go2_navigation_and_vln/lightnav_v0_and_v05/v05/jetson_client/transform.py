"""Go2 LightNav-0.5 SE(2) 平面刚体变换与推理延迟运动补偿模块。

坐标约定：
  - 平面位姿 (x, y, yaw)，单位：米 / 弧度；+x 向前，+y 向左，逆时针偏航为正。
核心原理：
  相机拍摄时刻 t0 的机器人位姿为 T_W_B(t0)，云端推理回包时刻 t1 的机器人位姿为 T_W_B(t1)。
  模型预测的 10 个路点 P_k 定义在拍摄时刻机身系 B(t0) 下；通过计算相对刚体变换
      T_B(t1)_B(t0) = T_W_B(t1)^{-1} · T_W_B(t0)
  将剩余未过期路点（t0 + k*dt > t1）重投影到当前机身系 B(t1)，补偿推理与网络传输期间的机身运动。

Provenance: recovered verbatim from historical session archived (2026-12-15 Jetson ~/robot_ws/lightnav-0.5/transform.py).
"""
from math import atan2, cos, isfinite, sin


def wrap(angle):
    return atan2(sin(angle), cos(angle))


def compose(a, b):
    """T_AB · T_BC → T_AC。把 B 系中的位姿 b 表达到 A 系。"""
    x, y, yaw = a
    u, v, heading = b
    c, s = cos(yaw), sin(yaw)
    return x + c * u - s * v, y + s * u + c * v, wrap(yaw + heading)


def relative(origin, pose):
    """T_WA⁻¹ · T_WB → T_AB。先减原点，再旋转 -yaw。"""
    x, y, yaw = origin
    dx, dy = pose[0] - x, pose[1] - y
    c, s = cos(yaw), sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy, wrap(pose[2] - yaw)


def compensate(points, capture_pose, reply_pose, capture_ns, ready_ns, dt_ns=100_000_000):
    """返回 (到期单调纳秒, x, y, yaw)。坐标系固定在回包时的机身，时间从拍摄算。"""
    if ready_ns < capture_ns or dt_ns <= 0:
        raise ValueError("时间顺序或路点间隔异常")
    points = tuple(points)
    for p in (capture_pose, reply_pose, *points):
        if len(p) != 3 or not all(map(isfinite, p)):
            raise ValueError("位姿必须是三个有限数")
    # 两个机身位姿都在 odom 系。只需计算一次 T_回包_拍摄。
    delta = relative(reply_pose, capture_pose)
    result = []
    for i, point in enumerate(points, start=1):
        due = capture_ns + i * dt_ns
        if due > ready_ns:
            result.append((due, *compose(delta, point)))
    return result


if __name__ == "__main__":
    # 纯数值例题，不访问 ROS、相机或网络。直行计划每 100 ms 前进 0.1 m。
    from math import pi
    points = [(i / 10, 0, 0) for i in range(1, 11)]
    ready = 235_000_000
    path = compensate(points, (0, 0, 0), (0.2, 0, pi / 2), 0, ready)
    assert len(path) == 8 and path[0][0] - ready == 65_000_000
    assert abs(path[-1][1]) < 1e-9 and abs(path[-1][2] + 0.8) < 1e-9
    for due, x, y, yaw in path:
        print(f"剩余 {(due - ready) / 1e6:3.0f} ms   x={x:.2f} m   y={y:.2f} m   yaw={yaw:.3f} rad")
