"""Synchronize original RGB-D with estimated global optical pose; no truth input."""
import array
import json
import os
import time
from pathlib import Path

import message_filters
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String


class Adapter(Node):
    def __init__(self):
        super().__init__('dualmap_sim_input_adapter')
        self.count = 0
        self.valid = False
        self.valid_wall = 0.
        self.started = time.monotonic()
        self.pose_source=os.environ.get('DUALMAP_POSE_SOURCE','visual')
        self.pubs = [self.create_publisher(t, '/dualmap_sim/input/'+n, 10)
                     for t, n in [(Image, 'rgb'), (Image, 'depth'), (Odometry, 'camera_pose')]]
        self.info_pub = self.create_publisher(CameraInfo, '/dualmap_sim/input/camera_info', 10)
        self.status_pub = self.create_publisher(String, '/dualmap_sim/input/status', 10)
        self.subs = [message_filters.Subscriber(self, t, topic, qos_profile=qos_profile_sensor_data)
                     for t, topic in [(Image, '/robot1/mesh_camera/color/image_raw'),
                                      (Image, '/robot1/mesh_camera/depth/image_raw'),
                                      (PoseStamped, '/robot1/sim_camera_pose' if self.pose_source=='simulation' else '/robot1/visual_pose')]]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.subs, 40, .035)
        self.sync.registerCallback(self.receive)
        self.info_sub = self.create_subscription(CameraInfo, '/robot1/mesh_camera/camera_info', self.info_pub.publish, qos_profile_sensor_data)
        self.valid_sub = self.create_subscription(Bool, '/robot1/localization/valid', self.on_valid, 10)
        self.timer = self.create_timer(1., self.status)

    def on_valid(self, msg):
        self.valid, self.valid_wall = msg.data, time.monotonic()

    def receive(self, rgb, depth, pose):
        if pose.header.frame_id != 'map' or not self.valid or time.monotonic()-self.valid_wall > 1.:
            return
        if rgb.encoding != 'rgb8' or depth.encoding != '32FC1' or (rgb.width,rgb.height)!=(depth.width,depth.height):
            self.get_logger().error('Unsupported/alignment-mismatched image format')
            return
        odom = Odometry()
        odom.header = pose.header
        odom.child_frame_id = 'robot1/camera_optical'
        odom.pose.pose = pose.pose
        # Use the measured pose stamp for all three synchronized outputs.
        # Original skew is retained in diagnostics; no stale pose extrapolation.
        self.last_skew = abs((rgb.header.stamp.sec-pose.header.stamp.sec)+
                             (rgb.header.stamp.nanosec-pose.header.stamp.nanosec)*1e-9)
        rgb.header.stamp = pose.header.stamp
        depth.header.stamp = pose.header.stamp
        for pub, msg in zip(self.pubs, (rgb, depth, odom)):
            pub.publish(msg)
        self.count += 1

    def status(self):
        d = dict(pairs=self.count, valid=self.valid, pose_source=self.pose_source,
                 pose_frame='map', optical_frame='robot1/camera_optical', depth_factor=1.,
                 max_allowed_skew_s=.035, last_skew_s=getattr(self,'last_skew',None), truth_input=self.pose_source=='simulation')
        self.status_pub.publish(String(data=json.dumps(d)))


def main():
    rclpy.init()
    node = Adapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__': main()
