"""Go2 CAD RGB-D and explicitly labelled simulator pose source, without GS.

Physics stays in the actuator-driven mjlab worker. This bridge supplies privileged
simulation localization for the mapping UI experiment; it does not run SLAM.
"""
import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool
from rosgraph_msgs.msg import Clock
from scipy.spatial.transform import Rotation
from osmo360_real2sim.transport import send_packet, recv_packet


class Sensors(Node):
    def __init__(self, run):
        super().__init__('dualmap_go2_sim_sensors')
        self.run=run; self.command=[0.]*5; self.command_wall=0.; self.frames=0;self.started=time.monotonic();self.capture_times=[]
        self.stream=socket.create_connection(('127.0.0.1',15712),timeout=15)
        self.stream.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        self.create_subscription(Twist,'/robot1/cmd_vel',self.on_command,10)
        self.rgb=self.create_publisher(Image,'/robot1/mesh_camera/color/image_raw',10)
        self.depth=self.create_publisher(Image,'/robot1/mesh_camera/depth/image_raw',10)
        self.info=self.create_publisher(CameraInfo,'/robot1/mesh_camera/camera_info',10)
        self.camera=self.create_publisher(PoseStamped,'/robot1/sim_camera_pose',10)
        self.base=self.create_publisher(PoseStamped,'/robot1/sim_base_pose',10)
        self.valid=self.create_publisher(Bool,'/robot1/localization/valid',10)
        self.clock=self.create_publisher(Clock,'/clock',10)
        self.timer=self.create_timer(.05,self.capture)

    def on_command(self,msg):
        self.command=[float(msg.linear.x),float(msg.linear.y),0.,float(msg.angular.z),0.]
        self.command_wall=time.monotonic()

    def pose(self,matrix,stamp):
        matrix=np.asarray(matrix); msg=PoseStamped();msg.header.frame_id='map';msg.header.stamp=stamp
        msg.pose.position.x,msg.pose.position.y,msg.pose.position.z=map(float,matrix[:3,3])
        q=Rotation.from_matrix(matrix[:3,:3]).as_quat()
        msg.pose.orientation.x,msg.pose.orientation.y,msg.pose.orientation.z,msg.pose.orientation.w=map(float,q)
        return msg

    def capture(self):
        started=time.monotonic()
        command=self.command if time.monotonic()-self.command_wall<.35 else [0.]*5
        send_packet(self.stream,dict(op='step',dt=.05,command=command))
        state,blobs=recv_packet(self.stream)
        if not state.get('ok') or len(blobs)<2:raise RuntimeError(str(state.get('error','Invalid camera response')))
        seconds=float(state['sim_time']);clock=Clock();clock.clock.sec=int(seconds)
        clock.clock.nanosec=int((seconds-int(seconds))*1e9);stamp=clock.clock;self.clock.publish(clock)
        h,w=int(state['height']),int(state['width'])
        camera=self.pose(state['truth_camera_pose'],stamp);base=self.pose(state['truth_base_pose'],stamp)
        for pub,data,encoding,step in ((self.rgb,blobs[0],'rgb8',w*3),(self.depth,blobs[1],'32FC1',w*4)):
            image=Image();image.header.stamp=stamp;image.header.frame_id='robot1/camera_optical'
            image.height=h;image.width=w;image.encoding=encoding;image.step=step;image.data=data
            pub.publish(image)
        info=CameraInfo();info.header.stamp=stamp;info.header.frame_id='robot1/camera_optical';info.width=w;info.height=h
        fx=w/2;info.k=[fx,0.,(w-1)/2,0.,fx,(h-1)/2,0.,0.,1.];self.info.publish(info)
        self.camera.publish(camera);self.base.publish(base);self.valid.publish(Bool(data=True));self.frames+=1
        self.capture_times.append(time.monotonic()-started)
        self.capture_times=self.capture_times[-100:]
        if self.frames%20==0:
            report=dict(source='simulation ground-truth pose (not SLAM)',frames=self.frames,sim_time=seconds,
                wall_time=time.time(),average_hz=self.frames/max(.1,time.monotonic()-self.started),
                capture_ms=float(np.mean(self.capture_times)*1000),cad_render_ms=state.get('cad_render_ms'),
                camera_pose=state['truth_camera_pose'],base_pose=state['truth_base_pose'],policy_global_position_input=False)
            p=self.run/'sensor-status.tmp.json';p.write_text(json.dumps(report));p.replace(self.run/'sensor-status.json')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    rclpy.init();node=Sensors(args.run);print('DUALMAP_SIM_SENSORS_READY pose_source=simulation',flush=True)
    try:rclpy.spin(node)
    finally:node.stream.close();node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
