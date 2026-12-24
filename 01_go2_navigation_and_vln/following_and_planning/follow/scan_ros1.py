"""ROS 1 client inside go2-scan-noetic reusing main SCAN planner, local_path and cmd_vel_dryrun."""
import base64
import json
import sys
import threading
import time

import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import PointCloud2

from follow_goal import follow_goal

FRAME = 'odom_lio'

out_lock = threading.Lock()
state_lock = threading.Lock()
latest = {}
last_cloud_emit = 0.0
current_goal = None
goal_ros_stamp = None


def emit(payload):
    with out_lock:
        print(json.dumps(payload), flush=True)


def slice_xy(grid, z):
    if not grid or not grid.width:
        return np.empty((0, 2), dtype=np.float32)
    pts = np.ndarray((grid.width * grid.height, 3), '<f4', grid.data, strides=(grid.point_step, 4))
    return pts[np.abs(pts[:, 2] - z) <= 0.12, :2].copy()


def on_sensor(msg, key):
    global last_cloud_emit
    now_mono = time.monotonic()
    with state_lock:
        latest[key] = (now_mono, msg)
        body_e = latest.get('odom_vehicle')
    if key == 'clouds_lidar' and body_e and msg.header.frame_id == FRAME and (now_mono - last_cloud_emit) >= 0.18:
        last_cloud_emit = now_mono
        pos = body_e[1].pose.pose.position
        xyz = np.ndarray((msg.width * msg.height, 3), '<f4', msg.data, strides=(msg.point_step, 4))
        origin = [pos.x, pos.y, pos.z]
        rel = xyz - np.asarray(origin, np.float32)
        rel = rel[(np.abs(rel[:, :2]) < 10).all(axis=1) & (rel[:, 2] > -0.45) & (rel[:, 2] < 2.4)]
        if len(rel):
            packed = np.rint(rel[::max(1, (len(rel) + 2999) // 3000)] * 100).astype('<i2')
            emit(dict(cloud=base64.b64encode(packed).decode(), origin=origin, stamp=time.time()))


def on_path(msg):
    with state_lock:
        goal = current_goal
        min_stamp = goal_ros_stamp
    if goal is None or min_stamp is None or len(msg.poses) < 2:
        return
    if msg.header.stamp.to_sec() + 0.05 < min_stamp:
        return
    samples = [[p.pose.position.x, p.pose.position.y] for p in msg.poses]
    emit(dict(stamp=time.time(), goal=list(goal), path=samples))


def on_cmd(msg):
    with state_lock:
        active = current_goal is not None
    if active:
        emit(dict(cmd=[round(msg.linear.x, 4), round(msg.linear.y, 4), round(msg.angular.z, 4)]))
    else:
        emit(dict(cmd=[0.0, 0.0, 0.0]))


def main():
    global current_goal, goal_ros_stamp
    rospy.init_node('go2_follow_scan_client', disable_signals=True)
    goal_pub = rospy.Publisher('/move_base_simple/goal', PoseStamped, queue_size=1)

    for topic, typ in (
        ('/LIO/odom_vehicle', Odometry),
        ('/LIO/clouds_lidar', PointCloud2),
        ('/grid_map/occupancy_inflate', PointCloud2),
    ):
        rospy.Subscriber(topic, typ, on_sensor, callback_args=topic.split('/')[-1], queue_size=1, buff_size=2**22)
    rospy.Subscriber('/scan/local_path', Path, on_path, queue_size=1)
    rospy.Subscriber('/scan/cmd_vel_dryrun', Twist, on_cmd, queue_size=1)

    try:
        sent = None
        sent_at = 0.0
        for line in sys.stdin:
            payload = json.loads(line)
            if isinstance(payload, dict):
                force = bool(payload.get('force'))
                target = payload.get('target')
            else:
                force, target = False, payload

            if target is None:
                sent = None
                with state_lock:
                    current_goal = None
                    goal_ros_stamp = None
                continue

            now_mono = time.monotonic()
            with state_lock:
                body_e = latest.get('odom_vehicle')
                grid_e = latest.get('occupancy_inflate')

            if not (body_e and (now_mono - body_e[0]) < 2.5):
                emit(dict(hold='stale', stamp=time.time()))
                continue
            if goal_pub.get_num_connections() == 0:
                emit(dict(hold='booting', stamp=time.time()))
                continue

            pos = body_e[1].pose.pose.position
            cells = slice_xy(grid_e[1], pos.z) if (grid_e and (now_mono - grid_e[0]) < 3.0) else np.empty((0, 2), np.float32)
            goal, status = follow_goal((pos.x, pos.y), target[1:3], cells, None if force else sent)

            if goal is None:
                sent = None
                with state_lock:
                    current_goal = None
                    goal_ros_stamp = None
                emit(dict(hold=status, stamp=time.time()))
                continue

            with state_lock:
                current_goal = goal

            if force or sent is None or np.hypot(goal[0] - sent[0], goal[1] - sent[1]) >= 0.08:
                if not force and (now_mono - sent_at) < 0.22:
                    continue
                msg = PoseStamped()
                msg.header.frame_id = FRAME
                msg.header.stamp = rospy.Time.now()
                msg.pose.position.x = goal[0]
                msg.pose.position.y = goal[1]
                msg.pose.position.z = 0.0
                msg.pose.orientation.w = 1.0
                with state_lock:
                    goal_ros_stamp = msg.header.stamp.to_sec()
                goal_pub.publish(msg)
                sent, sent_at = goal, now_mono
                emit(dict(goal_update=list(goal), stamp=time.time()))
    finally:
        rospy.signal_shutdown('bridge closed')


if __name__ == '__main__':
    main()
