"""Path following and loopback Viser UI, with an explicit pose-source setting.

Pose/depth freshness and observed footprint checks gate the Go2 policy.
The default three-view simulation uses simulator poses, not visual SLAM.
"""
import argparse
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path as RosPath
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
import viser
from viewer_compat import install
install()
from console_server import start_console
from map_catalog import catalog, display_objects, label_position
from map_settings import DEFAULTS, load_settings, save_settings, validate_patch, preview_cloud
from execution_planner import plan_observed
from semantic_query import normalize_query


def wrap(x): return math.atan2(math.sin(x),math.cos(x))


def atomic_json(path,data):
    p=path.with_suffix('.tmp.json');p.write_text(json.dumps(data,ensure_ascii=False));p.replace(path)


def distance_to_box(xy,bounds):
    lo,hi=np.asarray(bounds[0])[:2],np.asarray(bounds[1])[:2]
    return float(np.linalg.norm(np.maximum(np.maximum(lo-xy,xy-hi),0.)))


def synchronized(method):
    def call(self,*args,**kwargs):
        with self.command_lock:return method(self,*args,**kwargs)
    return call


class Control(Node):
    def __init__(self,run):
        super().__init__('dualmap_sim_control')
        self.run=run
        self.map_dir=run;self.map_id=None;self.map_pending=False
        self.labels={};self.visual_map=None;self.camera_frames=0;self.camera_started=time.monotonic()
        self.camera_updated=0.;self.ui_updates=0;self.ui_stop=threading.Event()
        self.camera_condition=threading.Condition()
        self.command_lock=threading.RLock()
        self.settings_file=run.parent.parent/'map-settings.json'
        self.map_settings=load_settings(self.settings_file)
        self.settings_revision=0;self.render_revision=-1;self.rendered_points=0
        self.geometry_colors=np.zeros((0,3),np.uint8)
        self.pose=None;self.pose_wall=0.;self.valid=False;self.valid_wall=0.
        self.rgb=None;self.depth=None;self.depth_wall=0.
        self.mode='idle';self.reason='idle';self.path=np.zeros((0,2));self.path_index=0
        self.target=None;self.mapper={};self.adapter={};self.trace=[];self.trajectory=[]
        self.created=time.monotonic();self.last_trace=0.;self.last_ui=0.;self.last_cloud=0.
        self.map_route=[[2.4,.4],[2.6,.6]];self.route_index=0
        self.cloud=np.zeros((0,3));self.obstacles=np.zeros((0,2));self.scan_start=0.;self.query_text='chair'
        self.query_started=0.;self.task_generation=0;self.path_generation=0
        self.path_source='none';self.mapping_done=False
        self.physics_ui_last=None;self.physics_ui_ack=None
        self.pose_source=os.environ.get('DUALMAP_POSE_SOURCE','visual')
        self.console_commands=queue.Queue();self.camera_jpeg=b'';self.auto_follow=False
        self.geometry=np.zeros((0,3));self.last_geometry=0.;self.last_status={}
        self.geometry_handle=None;self.console_error='';self.object_handles=[]
        self.pub=self.create_publisher(Twist,'/robot1/cmd_vel',10)
        self.status_pub=self.create_publisher(String,'/dualmap_sim/control/status',10)
        self.query_pub=self.create_publisher(String,'/dualmap_sim/query',10)
        self.command_pub=self.create_publisher(String,'/dualmap_sim/command',10)
        self.subs=[self.create_subscription(PoseStamped,'/robot1/sim_base_pose' if self.pose_source=='simulation' else '/robot1/base_pose',self.on_pose,10),
          self.create_subscription(Bool,'/robot1/localization/valid',self.on_valid,10),
          self.create_subscription(Image,'/robot1/mesh_camera/color/image_raw',self.on_rgb,qos_profile_sensor_data),
          self.create_subscription(Image,'/robot1/mesh_camera/depth/image_raw',self.on_depth,qos_profile_sensor_data),
          self.create_subscription(RosPath,'/action_path',self.on_path,10),
          self.create_subscription(String,'/dualmap_sim/target',self.on_target,10),
          self.create_subscription(String,'/dualmap_sim/status',self.on_mapper,10),
          self.create_subscription(String,'/dualmap_sim/input/status',lambda m:setattr(self,'adapter',json.loads(m.data)),10),
          self.create_subscription(String,'/dualmap_sim/control/command',lambda m:self.command(m.data),10)]
        self.server=viser.ViserServer(host='127.0.0.1',port=18880,label='DualMap · Go2 simulation')
        self.server.gui.configure_theme(dark_mode=True,show_logo=False,show_share_button=False)
        self.server.scene.set_up_direction('+z')
        self.grid_handle=self.server.scene.add_grid('/ground',width=10,height=10)
        self.server.scene.add_frame('/world',axes_length=.3,axes_radius=.008)
        self.server.initial_camera.position=(5.,-3.,3.)
        self.server.initial_camera.look_at=(3.,.35,.3)
        self.server.initial_camera.up_direction=(0.,0.,1.)
        if os.environ.get('DUALMAP_THREE_VIEW')!='1':
            self.server.gui.add_markdown('**DualMap × Go2 · 独立仿真**\n\nReplicaCAD RGB-D → 语义地图 → 文本查询 → 原生规划 → Go2 行走')
            self.info=self.server.gui.add_markdown('等待相机和视觉定位…')
            with self.server.gui.add_folder('操作',expand_by_default=True):
                self.text=self.server.gui.add_text('目标描述',initial_value='chair')
                self.mapping_button=self.server.gui.add_button('采集建图路线')
                self.mapping_button.on_click(lambda _:self.command('map_route'))
                self.server.gui.add_button('保存在线地图快照').on_click(lambda _:self.command('save'))
                self.server.gui.add_button('继续增量扫描').on_click(lambda _:self.command('scan'))
                self.server.gui.add_button('查询并规划').on_click(lambda _:self.command('query:'+self.text.value))
                self.server.gui.add_button('执行已规划路径').on_click(lambda _:self.command('follow'))
                self.server.gui.add_button('停止').on_click(lambda _:self.command('stop'))
                self.server.gui.add_button('重载已保存地图').on_click(lambda _:self.command('reload'))
            with self.server.gui.add_folder('短时遥控',expand_by_default=False):
                self.server.gui.add_button('前进 1 秒').on_click(lambda _:self.command('teleop:0.12,0'))
                self.server.gui.add_button('左转 1 秒').on_click(lambda _:self.command('teleop:0,0.3'))
                self.server.gui.add_button('右转 1 秒').on_click(lambda _:self.command('teleop:0,-0.3'))
            with self.server.gui.add_folder('相机',expand_by_default=True):
                self.rgb_handle=self.server.gui.add_image(np.zeros((272,480,3),np.uint8),label='RGB')
                self.depth_handle=self.server.gui.add_image(np.zeros((272,480,3),np.uint8),label='深度')
        else:
            from types import SimpleNamespace
            self.info=SimpleNamespace(content='');self.mapping_button=SimpleNamespace(disabled=False)
            self.rgb_handle=SimpleNamespace(image=None);self.depth_handle=SimpleNamespace(image=None)
        self.timer=self.create_timer(.05,self.tick)
        self.server.gui.main_panel.minimize()
        @self.server.on_client_connect
        def configure_embedded_view(client):
            def ready_view():
                if client.client_id not in self.server.get_clients():return
                client.camera.position=(5.,-3.,3.)
                client.camera.look_at=(2.7,.3,.5)
                client.camera.up_direction=(0.,0.,1.)
                client.gui.main_panel.minimize()
            threading.Timer(1.5,ready_view).start()
        self.console=start_console(self)
        self.ui_thread=threading.Thread(target=self.ui_loop,name='map-display',daemon=True)
        self.ui_thread.start()
        print('DUALMAP_CONTROL_READY http://127.0.0.1:18880',flush=True)

    def on_mapper(self,m):
        status=json.loads(m.data)
        path=Path(status.get('run',str(self.run)))
        # Only consume our mapper-owned workspace maps/runs.
        workspace=self.run.parent.parent.resolve()
        if path.resolve().parent not in (workspace/'maps',workspace/'runs'):return
        changed=status.get('map_id',path.name)!=self.map_id
        self.mapper=status
        if changed:
            self.map_dir=path;self.map_id=status.get('map_id',path.name)
            self.path=np.zeros((0,2));self.target=None;self.mode='idle';self.auto_follow=False
            self.geometry=np.zeros((0,3));self.obstacles=np.zeros((0,2));self.trajectory=[]
            self.visual_map=None;self.last_geometry=0.;self.last_cloud=0.
            self.pending_native_path=None;self.resume_online=False
        if status.get('transitioning'):self.map_transition_seen=True
        ready=status.get('state') in ('new_map_ready','map_reloaded')
        if status.get('state','').startswith('error:') or (ready and (changed or getattr(self,'map_transition_seen',False))):
            self.map_pending=False
        if status.get('state','').startswith('error:'):
            self.mode='idle';self.auto_follow=False;self.resume_online=False
            self.path=np.zeros((0,2));self.publish_zero()
        if status.get('query_error') and (self.auto_follow or self.mode in ('follow','align') or self.reason=='waiting_for_path'):
            self.mode='idle';self.auto_follow=False;self.resume_online=False
            self.path=np.zeros((0,2));self.reason='navigation_unavailable';self.publish_zero()
        self.publish_zero() if status.get('transitioning') else None

    def ui_loop(self):
        while not self.ui_stop.wait(.10):
            try:
                if self.last_status:self.update_ui(dict(self.last_status));self.ui_updates+=1
            except Exception as exc:self.get_logger().warning('UI update: '+str(exc))

    def on_pose(self,m):
        if m.header.frame_id!='map':return
        p,q=m.pose.position,m.pose.orientation
        self.pose=np.array([p.x,p.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))])
        self.pose_wall=time.monotonic()
        if not self.trajectory or np.linalg.norm(self.pose[:2]-self.trajectory[-1][:2])>.015:
            self.trajectory.append(self.pose.copy())

    def on_valid(self,m):self.valid,self.valid_wall=m.data,time.monotonic()

    def on_rgb(self,m):
        if m.encoding=='rgb8':
            self.rgb=np.frombuffer(m.data,np.uint8).reshape(m.height,m.width,3).copy()
            ok,jpeg=cv2.imencode('.jpg',self.rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,85])
            if ok:
                with self.camera_condition:
                    self.camera_jpeg=jpeg.tobytes();self.camera_frames+=1;self.camera_updated=time.time()
                    self.camera_condition.notify_all()

    def on_depth(self,m):
        if m.encoding=='32FC1':
            self.depth=np.frombuffer(m.data,np.float32).reshape(m.height,m.width).copy()
            self.depth_wall=time.monotonic()

    @synchronized
    def on_target(self,m):
        target=json.loads(m.data)
        moving=self.mode in ('follow','align') or getattr(self,'resume_online',False)
        if target is None:
            self.target=None;self.auto_follow=False;self.resume_online=False
            self.path=np.zeros((0,2))
            if moving:
                self.mode='idle';self.reason='target_invalidated';self.publish_zero()
            return
        if moving and target.get('path_stamp_ns')!=(self.target or {}).get('path_stamp_ns'):
            self.resume_online=True;self.mode='idle';self.publish_zero()
        self.target=target
        pending=getattr(self,'pending_native_path',None)
        if pending is not None:
            stamp=pending.header.stamp.sec*1000000000+pending.header.stamp.nanosec
            if target.get('path_stamp_ns')==stamp:
                self.pending_native_path=None;self.on_path(pending)

    @synchronized
    def on_path(self,m):
        if m.header.frame_id!='map' or getattr(self,'map_pending',False):return
        if len(m.poses)<2:
            self.path=np.zeros((0,2));self.path_index=0
            if self.mode=='follow':self.mode='idle';self.reason='path_invalidated'
            return
        stamp=m.header.stamp.sec*1000000000+m.header.stamp.nanosec
        expected=(getattr(self,'target',None) or {}).get('path_stamp_ns')
        if expected is not None and expected!=stamp:
            self.pending_native_path=m
            if self.mode in ('follow','align'):
                self.resume_online=True;self.mode='idle';self.publish_zero()
            return
        continuing=self.mode in ('follow','align') or getattr(self,'resume_online',False)
        if continuing:self.mode='idle';self.publish_zero()
        self.path=np.array([[p.pose.position.x,p.pose.position.y] for p in m.poses])
        if not np.isfinite(self.path).all():
            self.path=np.zeros((0,2));self.mode='idle';self.reason='nonfinite_path';self.publish_zero();return
        self.path_index=0;self.path_source='DualMap /action_path';self.path_generation+=1
        self.reason='path_ready'
        atomic_json(self.run/'received-path.json',dict(path=self.path.tolist(),source=self.path_source,frame='map'))
        if (self.auto_follow or continuing) and self.target:
            self.auto_follow=False;self.resume_online=False;self.command('follow')

    @synchronized
    def command(self,command):
        self.console_error=''
        if command=='stop':
            self.mode='idle';self.reason='user_stop';self.auto_follow=False;self.resume_online=False
            if hasattr(self,'command_pub'):self.command_pub.publish(String(data='cancel'))
        elif command.startswith(('new:','load:')):
            self.mode='idle';self.reason='switching_map';self.auto_follow=False;self.map_pending=True;self.map_transition_seen=False
            self.path=np.zeros((0,2));self.target=None
            self.command_pub.publish(String(data=command))
        elif command in ('scan','pause'):
            self.auto_follow=False;self.path=np.zeros((0,2));self.target=None
            self.mode='idle';self.reason=command;self.resume_online=False
            self.command_pub.publish(String(data='cancel'));self.command_pub.publish(String(data=command))
        elif command.startswith('drive:'):
            if getattr(self,'map_pending',False) or getattr(self,'mapper',{}).get('transitioning'):self.publish_zero();return
            try:
                v,w=map(float,command.split(':',1)[1].split(','))
                if not math.isfinite(v+w):raise ValueError('nonfinite')
            except ValueError:return
            if self.mode in ('follow','align') or getattr(self,'auto_follow',False):
                self.command_pub.publish(String(data='cancel'))
            self.auto_follow=False
            self.teleop=(float(np.clip(v,-.10,.15)),float(np.clip(w,-.35,.35)))
            self.teleop_until=time.monotonic()+.4;self.mode='teleop';return
        elif command.startswith('overlay:'):
            atomic_json(self.run/'overlay-options.json',dict(visible=command.endswith(':on')));return
        elif command=='map_route':
            self.mode='map_route';self.route_index=0;self.mapping_done=False;self.reason='mapping_route'
        elif command=='save':
            self.command_pub.publish(String(data='save'));return
        elif command=='reload':
            self.mode='idle';self.reason=command
            self.command_pub.publish(String(data=command))
        elif command.startswith(('query:','go:')):
            if getattr(self,'map_pending',False) or self.mapper.get('transitioning'):
                self.publish_zero();return
            if self.mapper.get('global_objects',0)<1:
                self.console_error='尚无稳定全局对象，请继续移动扫描；无需结束或保存建图';self.reason='no_semantic_objects';return
            self.auto_follow=command.startswith('go:')
            try:self.query_text=normalize_query(command.split(':',1)[1])
            except ValueError as exc:self.console_error=str(exc);self.auto_follow=False;return
            self.mode='idle';self.query_started=time.monotonic()
            self.target=None;self.path=np.zeros((0,2));self.reason='waiting_for_path'
            self.query_pub.publish(String(data=self.query_text))
        elif command=='follow':
            if len(self.path)<2:self.reason='no_path';return
            if self.pose is None:self.reason='no_pose';return
            self.path_index=int(np.argmin(np.linalg.norm(self.path-self.pose[:2],axis=1)))
            if np.linalg.norm(self.path[self.path_index]-self.pose[:2])>.8:self.reason='path_too_far';return
            execution_meta={}
            if self.target and len(self.geometry)>100:
                try:
                    self.path,execution_meta=plan_observed(self.geometry,self.pose,self.target['bounds'])
                    self.path_index=0
                except ValueError as exc:
                    self.reason='execution_path_unavailable';self.console_error=str(exc);self.publish_zero();return
            elif self.target:
                for i in range(self.path_index+1,len(self.path)):
                    if distance_to_box(self.path[i],self.target['bounds'])<.46:
                        self.path=self.path[:max(self.path_index+2,i)]
                        break
            self.mode='follow';self.reason='following';self.task_generation+=1
            self.follow_start=self.pose.copy();self.follow_started=time.monotonic()
            atomic_json(self.run/'execution-path.json',dict(path=self.path.tolist(),source=self.path_source,
                target=self.target,standoff_box_m=.46,start=self.pose.tolist(),execution_adapter=execution_meta))
        elif command.startswith('teleop:'):
            v,w=map(float,command.split(':')[1].split(','))
            self.teleop=(float(np.clip(v,-.15,.15)),float(np.clip(w,-.35,.35)))
            self.teleop_until=time.monotonic()+1.;self.mode='teleop'
        self.publish_zero()

    def publish_zero(self):self.pub.publish(Twist())

    @synchronized
    def set_map_settings(self,patch):
        settings=validate_patch(self.map_settings,patch)
        save_settings(self.settings_file,settings)
        self.map_settings=settings;self.settings_revision+=1
        return dict(settings=settings,revision=self.settings_revision)

    @synchronized
    def console_state(self):
        return dict(control=self.last_status,mapper=self.mapper,target=self.target,
            pose_source=self.pose_source,error=self.console_error,run=self.run.name,
            geometry_points=len(self.geometry),connected=True,maps=catalog(self.run.parent.parent),
            map_pending=self.map_pending,camera=dict(frames=self.camera_frames,updated=self.camera_updated,
            average_hz=self.camera_frames/max(.1,time.monotonic()-self.camera_started)),map_labels=len(self.labels),
            display_updates=self.ui_updates,map_settings=self.map_settings,settings_revision=self.settings_revision,
            settings_defaults=DEFAULTS,rendered_points=self.rendered_points,
            overlay_visible=(json.loads((self.run/'overlay-options.json').read_text()).get('visible',True) if (self.run/'overlay-options.json').exists() else True))

    def poll_physics_ui(self):
        request_file=self.run/'physics-ui-command.json'
        if not request_file.exists():return
        try:
            request=json.loads(request_file.read_text())
            if request['id']==getattr(self,'physics_ui_last',None):return
            self.physics_ui_last=request['id']
            age=time.time()-float(request['created'])
            if not 0<=age<3.:return
            command=request['command']
            if command not in ('stop','follow','save','reload','map_route') and not command.startswith('query:'):return
            self.command(command)
            self.physics_ui_ack=dict(id=request['id'],command=command,received=time.time())
        except (OSError,ValueError,KeyError,TypeError):return

    def drive_to(self,goal,tolerance=.12):
        delta=np.asarray(goal)-self.pose[:2];distance=float(np.linalg.norm(delta))
        if distance<tolerance:return 0.,0.,True
        heading=wrap(math.atan2(delta[1],delta[0])-self.pose[2])
        w=float(np.clip(1.3*heading,-.35,.35))
        v=min(.15,.65*distance)*max(0.,math.cos(heading)) if abs(heading)<.55 else 0.
        return v,w,False

    def footprint_clear(self,xy,yaw):
        if len(self.obstacles)==0:return True
        delta=self.obstacles-np.asarray(xy)
        c,s=math.cos(yaw),math.sin(yaw)
        forward=c*delta[:,0]+s*delta[:,1];side=-s*delta[:,0]+c*delta[:,1]
        return not bool(np.any((np.abs(forward)<.38)&(np.abs(side)<.22)))

    def near_depth(self):
        if self.depth is None:return None
        h,w=self.depth.shape
        roi=self.depth[h//3:2*h//3,2*w//5:3*w//5]
        good=roi[np.isfinite(roi)&(roi>.05)]
        return float(np.percentile(good,5)) if len(good) else None

    @synchronized
    def tick(self):
        while hasattr(self,'console_commands') and not self.console_commands.empty():
            self.command(self.console_commands.get_nowait())
        self.poll_physics_ui()
        now=time.monotonic();v=w=0.
        fresh=self.valid and now-self.pose_wall<.7 and now-self.valid_wall<.7
        reason=self.reason
        if fresh and reason=='waiting_for_fresh_visual_pose':reason='ready'
        if not fresh or self.pose is None:
            reason='waiting_for_fresh_visual_pose'
        elif self.mode=='map_route':
            v,w,arrived=self.drive_to(self.map_route[self.route_index])
            reason='mapping_route'
            if arrived:
                self.route_index+=1
                if self.route_index==len(self.map_route):
                    self.mode='mapping_scan';self.scan_start=now;self.scan_yaw=self.pose[2]
        elif self.mode=='mapping_scan':
            elapsed=now-self.scan_start
            goal_yaw=self.scan_yaw+(.45 if elapsed<6 else -.45 if elapsed<15 else 0.)
            w=float(np.clip(1.2*wrap(goal_yaw-self.pose[2]),-.25,.25));reason='mapping_scan'
            if elapsed>23:
                self.mode='idle';self.mapping_done=True;reason='mapping_route_complete';w=0.
        elif self.mode=='teleop':
            if now<self.teleop_until:v,w=self.teleop;reason='teleop'
            else:self.mode='idle';reason='teleop_expired'
        elif self.mode=='follow':
            if now-self.follow_started>180:
                self.mode='idle';reason='navigation_timeout'
            else:
                while self.path_index<len(self.path)-1 and np.linalg.norm(self.path[self.path_index]-self.pose[:2])<.18:
                    self.path_index+=1
                goal=self.path[self.path_index]
                v,w,arrived=self.drive_to(goal,.12 if self.path_index==len(self.path)-1 else .14)
                reason='following'
                if arrived and self.path_index==len(self.path)-1:
                    self.mode='align';v=w=0.;reason='aligning_target'
        elif self.mode=='align':
            bearing=math.atan2(self.target['center'][1]-self.pose[1],self.target['center'][0]-self.pose[0]) if self.target else self.pose[2]
            heading_error=wrap(bearing-self.pose[2])
            w=float(np.clip(1.1*heading_error,-.3,.3));reason='aligning_target'
            if abs(heading_error)<.10:
                self.mode='idle';v=w=0.;reason='arrived'
                atomic_json(self.run/'navigation-result.json',dict(arrived=True,estimated_pose=self.pose.tolist(),
                    endpoint=self.path[-1].tolist(),endpoint_error_m=float(np.linalg.norm(self.pose[:2]-self.path[-1])),
                    travel_displacement_m=float(np.linalg.norm(self.pose[:2]-self.follow_start[:2])),
                    target_box_distance_m=distance_to_box(self.pose[:2],self.target['bounds']) if self.target else None,
                    facing_error_rad=abs(heading_error),
                    source=self.path_source,truth_used=self.pose_source=='simulation',wall_seconds=now-self.follow_started))
        depth=self.near_depth()
        if v>0 and (now-self.depth_wall>.7 or depth is None or depth<.50):
            v=0.;reason='depth_stop'
        if (v!=0 or w!=0) and self.pose is not None:
            predicted=self.pose[:2]+np.array([math.cos(self.pose[2]),math.sin(self.pose[2])])*v*.7
            if not self.footprint_clear(predicted,self.pose[2]+w*.7):
                v=w=0.;reason='footprint_stop'
        if not fresh:v=w=0.
        msg=Twist();msg.linear.x=float(v);msg.angular.z=float(w);self.pub.publish(msg)
        self.reason=reason
        d=dict(mode=self.mode,state=reason,valid=fresh,estimated_base_pose=self.pose.tolist() if self.pose is not None else None,
            command=[v,w],depth_min_m=depth,path_points=len(self.path),path_index=self.path_index,
            mapping_done=self.mapping_done,wall_elapsed=now-self.created,truth_used=getattr(self,'pose_source','visual')=='simulation',
            pose_source=getattr(self,'pose_source','visual'))
        self.last_status=d
        if getattr(self,'auto_follow',False) and self.target and len(self.path)>1 and self.mode=='idle' and self.reason=='path_ready':
            self.auto_follow=False;self.command('follow')
        if now-self.last_trace>.2:
            self.trace.append(d);self.last_trace=now
            atomic_json(self.run/'control-status.json',d)
            self.status_pub.publish(String(data=json.dumps(d)))
        if len(self.trace)%25==0:atomic_json(self.run/'control-trace.json',self.trace)

    def update_ui(self,d):
        settings=self.map_settings['display'];revision=self.settings_revision
        self.grid_handle.visible=settings['grid']
        atomic_json(self.run/'physics-overlay.json',dict(control=d,mapper=self.mapper,
            target=self.target,path=self.path.tolist(),trajectory=np.asarray(self.trajectory)[-1500:].tolist(),
            ui_ack=getattr(self,'physics_ui_ack',None),map_dir=str(self.map_dir)))
        map_dir=self.map_dir
        if self.visual_map!=map_dir:
            for name in ('/observed_geometry','/semantic_objects','/layout','/action_path','/target','/trajectory'):
                self.server.scene.add_frame(name,show_axes=False).visible=False
            for handle in self.labels.values():handle.remove()
            self.labels={};self.last_geometry=0.;self.last_cloud=0.;self.visual_map=map_dir
            self.geometry_handle=None;self.geometry_colors=np.zeros((0,3),np.uint8)
            self.render_revision=-1;self.rendered_points=0
        geometry_file=map_dir/'geometry.npz'
        geometry_changed=False
        if geometry_file.exists() and geometry_file.stat().st_mtime>self.last_geometry:
            with np.load(geometry_file) as data:
                self.geometry=data['points'];self.geometry_colors=data['colors']
            self.last_geometry=geometry_file.stat().st_mtime
            geometry_changed=True
            p=self.geometry
            self.obstacles=p[(p[:,2]>.14)&(p[:,2]<1.0),:2]
        if geometry_changed or revision!=self.render_revision:
            if len(self.geometry) and len(self.geometry)==len(self.geometry_colors):
                points,colors=preview_cloud(self.geometry,self.geometry_colors,settings)
                self.rendered_points=len(points)
                if len(points):
                    self.geometry_handle=self.server.scene.add_point_cloud('/observed_geometry',points=points,
                        colors=colors,point_size=settings['point_size'],point_shape=settings['point_shape'])
                elif self.geometry_handle is not None:self.geometry_handle.visible=False
            self.render_revision=revision
        self.mapping_button.disabled=bool(self.mapper.get('transitioning'))
        self.info.content=(f"状态：**{d['state']}** · 模式：{self.mode}\n\n"
            f"DualMap 帧：{self.mapper.get('frames',0)} · 全局物体：{self.mapper.get('global_objects',0)} · "
            f"局部物体：{self.mapper.get('local_objects',0)}\n\n"
            f"输入对数：{self.adapter.get('pairs',0)} · 路径点：{len(self.path)}\n\n"
            f"目标：{self.target.get('label','—') if self.target else '—'} · 原生规划器：Voronoi / Dijkstra / RRT")
        if self.rgb is not None:self.rgb_handle.image=self.rgb
        if self.depth is not None:
            z=np.nan_to_num(self.depth,nan=0.,posinf=0.)
            self.depth_handle.image=cv2.applyColorMap(np.uint8(np.clip(z/4.,0,1)*255),cv2.COLORMAP_TURBO)[:,:,::-1]
        if self.pose is not None:
            x,y,yaw=self.pose
            self.server.scene.add_frame('/robot',position=(x,y,.3),wxyz=(math.cos(yaw/2),0,0,math.sin(yaw/2)),axes_length=.35,axes_radius=.012)
        if len(self.trajectory)>1:
            p=np.array(self.trajectory);xyz=np.c_[p[:,:2],np.full(len(p),.08)]
            self.server.scene.add_line_segments('/trajectory',points=np.stack([xyz[:-1],xyz[1:]],axis=1),colors=(70,180,220),line_width=2.).visible=settings['trajectory']
        if len(self.path)>1:
            xyz=np.c_[self.path,np.full(len(self.path),.12)]
            self.server.scene.add_line_segments('/action_path',points=np.stack([xyz[:-1],xyz[1:]],axis=1),colors=(240,120,50),line_width=4.).visible=settings['path']
        if self.target:
            bounds=np.array(self.target['bounds']);center=bounds.mean(axis=0)
            self.server.scene.add_box('/target',dimensions=tuple(np.maximum(bounds[1]-bounds[0],.03)),position=tuple(center),color=(230,160,40),opacity=.2)
        cloud_file=map_dir/'cloud.npz'
        if cloud_file.exists() and cloud_file.stat().st_mtime>self.last_cloud:
            with np.load(cloud_file) as cloud:
                points,colors,layout=cloud['points'],cloud['colors'],cloud['layout']
            self.last_cloud=cloud_file.stat().st_mtime
            # The fused surface already carries RGB. Avoid rendering the same
            # geometry three times; semantics are conveyed by stable labels.
            if len(self.geometry)==0:
                if len(points):self.server.scene.add_point_cloud('/semantic_objects',points=points,colors=np.uint8(np.clip(colors,0,1)*255),point_size=.015)
                if len(layout):self.server.scene.add_point_cloud('/layout',points=layout,colors=np.full((len(layout),3),140,np.uint8),point_size=.008)
                p=np.concatenate([points,layout])
                self.obstacles=p[(p[:,2]>.12)&(p[:,2]<1.05),:2]
            records=display_objects(json.loads((map_dir/'objects.json').read_text())['objects'])
            wanted={obj['uid'] for obj in records}
            for uid in list(self.labels):
                if uid not in wanted:self.labels.pop(uid).remove()
            for obj in records:
                uid=obj['uid'];position=label_position(obj)
                if uid not in self.labels:
                    self.labels[uid]=self.server.scene.add_label('/labels/'+uid,obj.get('display_name',obj['label']),
                        position=position,font_screen_scale=.9,depth_test=False,anchor='bottom-center')
                else:
                    self.labels[uid].position=position
                    self.labels[uid].text=obj.get('display_name',obj['label'])
            atomic_json(self.run/'controller-footprint.json',dict(half_length_m=.38,half_width_m=.22,obstacle_height_m=[.12,1.05],points=len(self.obstacles)))
        for handle in self.labels.values():
            handle.visible=settings['labels'];handle.font_screen_scale=settings['label_scale']

    def close(self):
        self.publish_zero()
        self.ui_stop.set();self.ui_thread.join(timeout=3)
        if hasattr(self,'console'):self.console.shutdown()
        atomic_json(self.run/'control-trace.json',self.trace)
        self.server.stop()


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    rclpy.init();node=Control(args.run)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__':main()
