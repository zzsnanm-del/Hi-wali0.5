"""End-to-end acceptance observer; simulator truth is for scoring only."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from PIL import Image as PILImage
from scipy.spatial.transform import Rotation


class Acceptance(Node):
    def __init__(self,run):
        super().__init__('dualmap_sim_acceptance_observer')
        self.run=run;self.control={};self.mapper={};self.target=None;self.truth=[];self.commands=[]
        self.pub=self.create_publisher(String,'/dualmap_sim/control/command',10)
        self.subs=[
            self.create_subscription(String,'/dualmap_sim/control/status',lambda m:setattr(self,'control',json.loads(m.data)),10),
            self.create_subscription(String,'/dualmap_sim/status',lambda m:setattr(self,'mapper',json.loads(m.data)),10),
            self.create_subscription(String,'/dualmap_sim/target',lambda m:setattr(self,'target',json.loads(m.data)),10),
            self.create_subscription(PoseStamped,'/robot1/ground_truth/pose',self.truth_sample,10),
            self.create_subscription(Twist,'/robot1/cmd_vel',lambda m:self.commands.append((time.monotonic(),m.linear.x,m.angular.z)),10),
            self.create_subscription(Image,'/robot1/mesh_camera/color/image_raw',self.image,qos_profile_sensor_data),
        ]
        self.rgb=None
        robot=json.loads(Path('/workspace/habitat_gs_data/replicacad/physics/apt1_go2_v1/manifest.json').read_text())['robot']
        self.base_to_camera=np.eye(4)
        self.base_to_camera[:3,:3]=robot['camera_optical_rotation_base']
        self.base_to_camera[:3,3]=robot['camera_position_base']

    def image(self,m):
        self.rgb=np.frombuffer(m.data,np.uint8).reshape(m.height,m.width,3).copy()

    def truth_sample(self,m):
        # Never published to a control/mapping topic.
        p=m.pose.position;q=m.pose.orientation
        camera=np.eye(4);camera[:3,:3]=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix();camera[:3,3]=[p.x,p.y,p.z]
        base=camera@np.linalg.inv(self.base_to_camera)
        self.truth.append(dict(stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9,
            position=[p.x,p.y,p.z],base_position=base[:3,3].tolist(),quaternion=[q.x,q.y,q.z,q.w],wall=time.monotonic()))

    def spin(self,seconds):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:rclpy.spin_once(self,timeout_sec=.1)

    def wait(self,predicate,seconds,label):
        deadline=time.monotonic()+seconds;printed=0
        while time.monotonic()<deadline:
            rclpy.spin_once(self,timeout_sec=.1)
            if predicate():print('PASS',label,flush=True);return
            if time.monotonic()>printed:
                printed=time.monotonic()+10
                print(label, self.control.get('state'), self.mapper.get('frames'),self.mapper.get('global_objects'),flush=True)
        raise RuntimeError('Timeout: '+label+'; '+json.dumps(self.control))

    def command(self,text):
        self.pub.publish(String(data=text));print('COMMAND',text,flush=True)

    def map(self):
        self.wait(lambda:self.control.get('valid') and self.mapper.get('frames',0)>=15,120,'initial mapping and visual localization')
        if self.rgb is not None:PILImage.fromarray(self.rgb).save(self.run/'acceptance-before.png')
        self.command('map_route')
        self.wait(lambda:self.control.get('mapping_done'),150,'estimated-pose mapping route and scan')
        self.spin(3.)
        self.command('save')
        self.wait(lambda:self.mapper.get('frozen') and self.mapper.get('global_objects',0)>0,60,'native global map saved')
        self.command('reload')
        self.wait(lambda:self.mapper.get('state')=='map_reloaded',30,'native map reloaded')
        if self.rgb is not None:PILImage.fromarray(self.rgb).save(self.run/'acceptance-mapped.png')

    def navigate(self,text):
        self.wait(lambda:bool(self.control),30,'controller connected')
        self.command('query:'+text)
        self.wait(lambda:self.mapper.get('state')=='path_ready' and self.control.get('path_points',0)>=2,60,'language query and native path')
        self.spin(1.)
        start=len(self.truth)
        self.command('follow')
        self.spin(2.)
        self.command('stop')
        self.spin(.5)
        marker=time.monotonic();self.spin(1.)
        after=[c for c in self.commands if c[0]>marker]
        stopped=bool(after) and all(abs(c[1])+abs(c[2])<1e-8 for c in after)
        if not stopped:raise RuntimeError('Explicit stop did not zero commands')
        self.command('follow')
        self.wait(lambda:self.control.get('state')=='arrived',180,'Go2 reaches native-path endpoint')
        self.spin(1.)
        data=json.loads((self.run/'navigation-result.json').read_text())
        positions=np.array([s['position'] for s in self.truth[start:]])
        bases=np.array([s['base_position'] for s in self.truth[start:]])
        data['scoring_only_true_camera_path_m']=float(np.linalg.norm(np.diff(positions[:,:2],axis=0),axis=1).sum()) if len(positions)>1 else 0.
        data['stop_test_passed']=stopped
        data['scoring_only_true_base_path_m']=float(np.linalg.norm(np.diff(bases[:,:2],axis=0),axis=1).sum()) if len(bases)>1 else 0.
        data['query']=self.target
        data['scoring_truth_is_not_estimator_or_controller_input']=True
        (self.run/'acceptance-result.json').write_text(json.dumps(data,indent=2))
        (self.run/'scoring-only-truth.json').write_text(json.dumps(self.truth))
        if self.rgb is not None:PILImage.fromarray(self.rgb).save(self.run/'acceptance-arrived.png')
        print(json.dumps(data,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--phase',choices=['map','navigate','all'],default='all');p.add_argument('--text',default='chair')
    args=p.parse_args();rclpy.init();node=Acceptance(args.run)
    try:
        if args.phase in ('map','all'):node.map()
        if args.phase in ('navigate','all'):node.navigate(args.text)
    finally:
        node.command('stop');node.spin(.3);node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__':main()
