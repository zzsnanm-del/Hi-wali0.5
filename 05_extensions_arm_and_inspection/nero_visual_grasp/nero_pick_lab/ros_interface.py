"""ROS 2 coordinate input and calibrated RGB-D output for the NERO exercise."""
import csv
import json
import sys
import time
from collections import OrderedDict
from contextlib import nullcontext

import mujoco as mj
import numpy as np

from dds_transport import configure_local_rgbd
from grasp_node import CAMERA, FRAME

CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480


def run(lab, output, *, observer=None, sensor_renderer=None, speed=1.):
    sys.path.append("/usr/lib/python3/dist-packages")
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String
    from tf2_ros import TransformBroadcaster

    from robot_control import CAMERA_HISTORY_SECONDS, MotionInterrupted, RobotControl

    output.mkdir(parents=True,exist_ok=True)
    configure_local_rgbd()
    rclpy.init()
    node=Node("nero_grasp_lab")
    camera_frames = OrderedDict()
    transforms = TransformBroadcaster(node)
    result_pub=node.create_publisher(String,"/nero_lab/grasp_result",10)
    rgb_pub=node.create_publisher(Image,"/nero_lab/camera/rgb",qos_profile_sensor_data)
    depth_pub=node.create_publisher(Image,"/nero_lab/camera/depth",qos_profile_sensor_data)
    info_pub=node.create_publisher(CameraInfo,"/nero_lab/camera/info",qos_profile_sensor_data)
    w, h = CAMERA_WIDTH, CAMERA_HEIGHT
    data_file=output/"ros_attempts.csv"
    try:
        if observer is not None:
            observer.connect(node)
        context = (mj.Renderer(lab.m, width=w, height=h) if sensor_renderer is None
                   else nullcontext(sensor_renderer))
        with context as renderer:
            camera=lab.m.camera(CAMERA)
            f=float(h/(2*np.tan(np.deg2rad(camera.fovy[0])/2)))
            next_image=0.
            next_poll = 0.
            next_step = time.monotonic()
            period = lab.m.opt.timestep / speed
            depth_pixels = np.empty((h, w), dtype=np.float32)
            # The viewer retains a bounded set of independently owned RGB frames.
            rgb_pixels = np.empty((h, w, 3), dtype=np.uint8) if observer is None else None

            def tick():
                nonlocal next_image, next_poll
                now = time.monotonic()
                if now < next_poll:
                    return
                next_poll = now + .004
                rclpy.spin_once(node, timeout_sec=0.)
                control.check_abort()
                now = time.monotonic()
                if observer is not None:
                    observer.sync(now)
                if next_image>now:
                    return
                next_image=now+1/lab.cfg["camera_fps"]
                mj.mj_fwdPosition(lab.m, lab.d)
                stamp = node.get_clock().now().to_msg()
                captured_at = time.monotonic()
                position, rotation = lab.camera_pose()
                while camera_frames and now - next(iter(camera_frames.values()))[0] > CAMERA_HISTORY_SECONDS:
                    camera_frames.popitem(last=False)
                camera_frames[(stamp.sec, stamp.nanosec)] = (now, (position, rotation))

                transform = TransformStamped()
                transform.header.frame_id = FRAME
                transform.header.stamp = stamp
                transform.child_frame_id = CAMERA
                translation = transform.transform.translation
                translation.x, translation.y, translation.z = map(float, position)
                quaternion = np.empty(4)
                mj.mju_mat2Quat(quaternion, rotation.ravel())
                orientation = transform.transform.rotation
                orientation.w, orientation.x, orientation.y, orientation.z = map(float, quaternion)
                transforms.sendTransform(transform)

                renderer.update_scene(lab.d,camera=CAMERA)
                for encoding, publisher, step, buffer in (
                    ("rgb8", rgb_pub, w * 3, rgb_pixels),
                    ("32FC1", depth_pub, w * 4, depth_pixels),
                ):
                    if encoding=="32FC1":
                        renderer.enable_depth_rendering()
                    pixels = renderer.render(out=buffer)
                    renderer.disable_depth_rendering()
                    msg=Image()
                    msg.header.frame_id=CAMERA
                    msg.header.stamp=stamp
                    msg.width,msg.height,msg.encoding,msg.step=w,h,encoding,step
                    msg.data=pixels.tobytes()
                    publisher.publish(msg)
                    if observer is not None and encoding == "rgb8":
                        observer.on_frame(stamp, pixels, captured_at)
                info=CameraInfo(width=w,height=h,distortion_model="plumb_bob",d=[0.]*5,
                                k=[f,0.,w/2,0.,f,h/2,0.,0.,1.],
                                r=[1.,0.,0.,0.,1.,0.,0.,0.,1.],
                                p=[f,0.,w/2,0.,0.,f,h/2,0.,0.,0.,1.,0.])
                info.header.frame_id=CAMERA
                info.header.stamp=stamp
                info_pub.publish(info)

            with data_file.open("a", newline="", encoding="utf-8") as file:
                log=csv.writer(file)
                if file.tell()==0:
                    log.writerow(["color","success","reason","detail"])
                def record_pick(result):
                    log.writerow(result.values())
                    file.flush()
                    result_pub.publish(String(data=json.dumps(result)))
                    node.get_logger().info(str(result))

                control = RobotControl(lab, node, camera_frames, record_pick, observer)

                def alive():
                    return rclpy.ok() and (observer is None or observer.is_running())

                def pace():
                    nonlocal next_step
                    now = time.monotonic()
                    next_step = max(next_step + period, now - .025)
                    if next_step > now:
                        time.sleep(next_step - now)

                def checkpoint():
                    if not alive():
                        raise MotionInterrupted("stopped", "The simulation is closing")
                    tick()
                    control.check_abort()

                def after_step(_lab):
                    tick()
                    pace()

                lab.on_checkpoint = checkpoint
                lab.on_step = after_step
                lab.on_phase = control.set_state
                while alive():
                    tick()
                    if control.pending:
                        control.run_pending()
                    else:
                        lab.advance(lab.target)
                        pace()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        lab.on_step = lab.on_checkpoint = lab.on_phase = None
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
