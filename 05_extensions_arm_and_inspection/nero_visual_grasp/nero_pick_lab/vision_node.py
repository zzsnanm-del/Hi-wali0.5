#!/usr/bin/env python3
"""NERO eye-in-hand RGB-D color localization.

Default: detection only, no grasp commands.
A ROS trigger or --publish sends one fresh detection to the grasp node.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from dds_transport import configure_local_rgbd

COLORS = ('red', 'green', 'blue')
CAMERA = 'camera_optical'
FRAME = 'world'
TRIGGER_SECONDS = 5


def rotate(q, v):
    """Rotate vector v using ROS quaternion (x,y,z,w)."""
    u = np.array([q.x, q.y, q.z], dtype=float)
    w = float(q.w)
    v = np.asarray(v, dtype=float)
    return v + 2.0 * np.cross(u, w * v + np.cross(u, v))


class VisionNode(Node):
    def __init__(self, color, publish):
        super().__init__("nero_color_vision")

        self.colors = COLORS if color == "all" else (color,)
        self.last_log = 0.0
        self.request = None

        cfg = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf-8"))
        self.edge = float(cfg["cube_edge_m"])
        self.center_z = float(cfg["surface_z"]) + self.edge / 2

        self.bridge = CvBridge()
        self.rgb_cache = {}
        self.depth_cache = {}
        self.info_cache = {}
        self.transforms = {}
        self.last_frame = (0, 0)

        for msg_type, suffix, callback in (
            (Image, "rgb", self.on_rgb),
            (Image, "depth", self.on_depth),
            (CameraInfo, "info", self.on_info),
        ):
            self.create_subscription(msg_type, f"/nero_lab/camera/{suffix}",
                                     callback, qos_profile_sensor_data)
        self.create_subscription(TFMessage, "/tf", self.on_tf, 20)
        self.create_subscription(String, "/nero_lab/vision/trigger", self.on_trigger, 10)
        self.metadata = self.create_publisher(String, "/nero_lab/vision/detections", 10)
        self.grasp_publishers = {
            name: self.create_publisher(PoseStamped, f"/nero_lab/detections/{name}", 10)
            for name in self.colors
        }

        if publish:
            self.on_trigger(String(data=color))
        self.create_timer(0.05, self.process)
        self.get_logger().info(f"视觉节点启动：{', '.join(self.colors)}")

    @staticmethod
    def stamp_key(msg):
        return (
            msg.header.stamp.sec,
            msg.header.stamp.nanosec,
        )

    @staticmethod
    def trim(cache):
        while len(cache) > 20:
            oldest = sorted(cache)[0]
            del cache[oldest]

    def on_rgb(self, msg):
        self.rgb_cache[self.stamp_key(msg)] = msg
        self.trim(self.rgb_cache)

    def on_depth(self, msg):
        self.depth_cache[self.stamp_key(msg)] = msg
        self.trim(self.depth_cache)

    def on_info(self, msg):
        self.info_cache[self.stamp_key(msg)] = msg
        self.trim(self.info_cache)

    def on_tf(self, msg):
        for transform in msg.transforms:
            if transform.header.frame_id == FRAME and transform.child_frame_id == CAMERA:
                self.transforms[self.stamp_key(transform)] = transform
        self.trim(self.transforms)

    def on_trigger(self, msg):
        color = msg.data.strip().lower()
        if color not in self.colors:
            self.get_logger().warning(f"当前节点未启用颜色 {color!r}")
            return
        stamp = self.get_clock().now().to_msg()
        self.request = (color, (stamp.sec, stamp.nanosec), time.monotonic() + TRIGGER_SECONDS)
        self.get_logger().info(f"收到抓取请求：{color}，等待下一帧有效检测")

    def color_mask(self, hsv, color):
        ranges = {
            "red": [
                ((0, 100, 75), (10, 255, 255)),
                ((170, 100, 75), (179, 255, 255)),
            ],
            "green": [
                ((35, 95, 65), (90, 255, 255)),
            ],
            # Saturation separates the blue block from the blue-gray tabletop.
            "blue": [
                ((95, 135, 65), (135, 255, 255)),
            ],
        }

        mask = np.zeros(
            hsv.shape[:2], dtype=np.uint8
        )

        for lower, upper in ranges[color]:
            mask |= cv2.inRange(
                hsv,
                np.array(lower, dtype=np.uint8),
                np.array(upper, dtype=np.uint8),
            )

        kernel = np.ones((3, 3), np.uint8)

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

        return mask

    def blue_top_center(self, mask, contour, depth, intrinsics, origin, rotation):
        """Locate the blue top face from its colored pixels and measured depth."""
        region = np.zeros_like(mask)
        cv2.drawContours(region, [contour], 0, 1, cv2.FILLED)
        v, u = np.nonzero(region & (mask != 0))
        z = depth[v, u]
        valid = np.isfinite(z) & (z > 0.05) & (z < 3.0)
        z, u, v = z[valid], u[valid], v[valid]
        fx, fy, cx, cy = intrinsics
        camera = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
        world = origin + rotate(rotation, camera)
        top_z = self.center_z + self.edge / 2
        face = world[np.abs(world[:, 2] - top_z) < 0.002]
        if len(face) < 20:
            return None
        lower, upper = np.percentile(face[:, :2], [1, 99], axis=0)
        span = upper - lower
        if np.any(span < self.edge * 0.7) or np.any(span > self.edge * 1.45):
            return None
        return np.r_[(lower + upper) / 2, np.median(face[:, 2]) - self.edge / 2]

    def detect(self, hsv, depth, info, transform, color):
        fx, fy = float(info.k[0]), float(info.k[4])
        cx, cy = float(info.k[2]), float(info.k[5])

        if fx <= 0 or fy <= 0:
            raise ValueError("相机内参无效")

        tf = transform.transform
        origin = np.array([
            tf.translation.x,
            tf.translation.y,
            tf.translation.z,
        ], dtype=float)

        # Camera optical -> world
        q = tf.rotation

        mask = self.color_mask(hsv, color)

        if color == "red":
            # Separate the raised cube from the red drop zone before finding contours.
            v, u = np.nonzero(mask)
            z = depth[v, u]
            valid = np.isfinite(z) & (z > 0.05) & (z < 3.0)
            mask[v[~valid], u[~valid]] = 0
            v, u, z = v[valid], u[valid], z[valid]
            camera = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
            world_z = origin[2] + rotate(q, camera)[:, 2]
            below_cube_center = world_z < self.center_z
            mask[v[below_cube_center], u[below_cube_center]] = 0

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        contours = sorted(
            contours,
            key=cv2.contourArea,
            reverse=True,
        )

        for contour in contours:
            if cv2.contourArea(contour) < 80:
                continue

            moments = cv2.moments(contour)

            if abs(moments["m00"]) < 1e-9:
                continue

            u = int(round(
                moments["m10"] / moments["m00"]
            ))
            v = int(round(
                moments["m01"] / moments["m00"]
            ))

            h, w = depth.shape
            u = int(np.clip(u, 0, w - 1))
            v = int(np.clip(v, 0, h - 1))

            # Take median depth near the mask center.
            x0, x1 = max(0, u-4), min(w, u+5)
            y0, y1 = max(0, v-4), min(h, v+5)

            patch = depth[y0:y1, x0:x1]
            active = mask[y0:y1, x0:x1] != 0

            valid = (
                active
                & np.isfinite(patch)
                & (patch > 0.05)
                & (patch < 3.0)
            )

            samples = patch[valid]

            if len(samples) < 4:
                continue

            z = float(np.median(samples))

            # Back-project to camera optical coordinates.
            camera_surface = np.array([
                (u - cx) * z / fx,
                (v - cy) * z / fy,
                z,
            ])

            world_surface = (
                origin + rotate(q, camera_surface)
            )

            # RGB-D sees the cube surface.
            # The grasp node requires the cube center.
            world_center = world_surface.copy()
            world_center[2] -= self.edge / 2

            # At oblique angles the blue silhouette includes a large side face.
            # Use the measured top-face footprint when enough of it is visible.
            if color == "blue":
                top_center = self.blue_top_center(mask, contour, depth, (fx, fy, cx, cy), origin, q)
                if top_center is not None:
                    world_center = top_center

            # Reject flat colored drop zones or
            # detections at incorrect heights.
            if abs(
                world_center[2] - self.center_z
            ) > 0.012:
                continue

            # Convert the corrected center back to
            # the optical frame at capture time.
            inverse_q = type("Quaternion", (), {
                "x": -q.x,
                "y": -q.y,
                "z": -q.z,
                "w": q.w,
            })()

            camera_center = rotate(
                inverse_q,
                world_center - origin,
            )

            return {
                "color": color,
                "bbox_xywh": list(cv2.boundingRect(contour)),
                "center_uv": [u, v],
                "camera_xyz": camera_center.tolist(),
                "world_xyz": world_center.tolist(),
            }

        return None

    def process(self):
        if self.request and time.monotonic() > self.request[2]:
            self.get_logger().warning(f"抓取请求过期：{self.request[0]}，未见有效的新检测")
            self.request = None

        shared = self.rgb_cache.keys() & self.depth_cache.keys() & self.info_cache.keys() & self.transforms.keys()
        key = max(shared, default=self.last_frame)
        if key <= self.last_frame:
            return
        self.last_frame = key
        rgb_msg = self.rgb_cache.pop(key)
        depth_msg = self.depth_cache.pop(key)
        info = self.info_cache.pop(key)
        tf = self.transforms.pop(key)
        if any(msg.header.frame_id != CAMERA for msg in (rgb_msg, depth_msg, info)):
            self.get_logger().warning("RGB、深度或内参的坐标系不是 camera_optical")
            return

        started_ns = time.perf_counter_ns()
        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
            depth = np.asarray(depth, dtype=np.float32)
            if rgb.shape[:2] != depth.shape or depth.shape != (info.height, info.width):
                raise ValueError("RGB、深度及内参的图像尺寸不一致")
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            detections = []
            for color in self.colors:
                result = self.detect(hsv, depth, info, tf, color)
                if result is not None:
                    detections.append(result)
        except (CvBridgeError, cv2.error, ValueError) as exc:
            self.get_logger().error(f"视觉处理失败: {exc}")
            return

        processing_ms = (time.perf_counter_ns() - started_ns) / 1e6
        frame_ns = key[0] * 1_000_000_000 + key[1]
        ready_ms = (self.get_clock().now().nanoseconds - frame_ns) / 1e6
        payload = {
            "stamp": list(key),
            "processing_ms": round(processing_ms, 1),
            "capture_to_result_ms": round(ready_ms, 1),
            "frame_id": CAMERA,
            "world_frame_id": FRAME,
            "width": info.width,
            "height": info.height,
            "detections": detections,
        }
        self.metadata.publish(String(data=json.dumps(payload)))

        if detections and time.monotonic() - self.last_log > 1.0:
            self.last_log = time.monotonic()
            for result in detections:
                self.get_logger().info(
                    f"{result['color']} 像素={result['center_uv']}, "
                    f"相机XYZ={np.round(result['camera_xyz'], 4)}, "
                    f"世界XYZ={np.round(result['world_xyz'], 4)}"
                )

        if not self.request or key <= self.request[1]:
            return
        for result in detections:
            if result["color"] != self.request[0]:
                continue
            msg = PoseStamped()
            msg.header = rgb_msg.header
            position = msg.pose.position
            position.x, position.y, position.z = result["camera_xyz"]
            msg.pose.orientation.w = 1.0
            self.grasp_publishers[result["color"]].publish(msg)
            self.request = None
            self.get_logger().info(f"已发送一次真实 RGB-D 检测坐标：{result['color']}")
            return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--color",
        choices=(*COLORS, "all"),
        default="red",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Publish one detection for grasping",
    )
    args = parser.parse_args()
    if args.publish and args.color == "all":
        parser.error("--publish requires a specific --color")

    cv2.setNumThreads(1)
    configure_local_rgbd()
    rclpy.init()
    node = VisionNode(
        args.color,
        args.publish,
    )

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
