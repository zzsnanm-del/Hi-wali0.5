"""Native parallel online mapping with resumable snapshots and ROS commands."""
import argparse
import gc
import json
import logging
import os
import queue
import signal
import shutil
import threading
import time
import traceback
import sys
from pathlib import Path

sys.path.insert(0, '/workspace/DualMap')

import cv2
import message_filters
import numpy as np
import open3d as o3d
import rclpy
from geometry_msgs.msg import PoseStamped
from hydra import compose, initialize_config_dir
from nav_msgs.msg import Odometry, Path as RosPath
from omegaconf import OmegaConf
from rclpy.node import Node
from rclpy.parameter import Parameter
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image
from std_msgs.msg import String

from online_core import OnlineDualmap as Dualmap
from online_checkpoint import checkpoint_directory, restore_runtime, save_checkpoint
from utils.logging_helper import setup_logging
from utils.types import DataInput, GoalMode
from observed_geometry import ObservedGeometry
from map_settings import DEFAULTS, load_settings, validate_patch
from map_catalog import SCENE, catalog, create, resolve, write_json
from instance_visualization import InstanceRegistry, render_instances


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


class Mapper(Node):
    def __init__(self, run):
        super().__init__('dualmap_sim_mapper')
        self.set_parameters([Parameter('use_sim_time',value=True)])
        self.session_dir = run
        self.workspace = run.parent.parent
        active = run/'active-map.json'
        if active.exists():
            try: run = resolve(self.workspace, json.loads(active.read_text())['id'], saved_only=False)
            except (ValueError, KeyError): pass
        self.run_dir = run
        self.transitioning = False
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = self.configure()
        setup_logging(output_path=str(run/'logs'), config_path=self.cfg.logging_config)
        self.core = Dualmap(self.cfg)
        self.latest = None
        self.pose = None
        self.base_pose = None
        self.geometry = self.new_geometry(run)
        self.instances=InstanceRegistry(run/'instance-ids.json')
        self.display_observations=[];self.segmentation_status={}
        if (run/'instances.json').exists():self.segmentation_status=json.loads((run/'instances.json').read_text())
        self.scanning = False
        self.pose_source=os.environ.get('DUALMAP_POSE_SOURCE','visual')
        self.last_stamp = None
        self.pairs = self.frames = self.errors = 0
        self.last_export = 0.
        self.saved=False;self.dirty=False;self.saved_frames=0;self.snapshot_version=None
        self.frozen=False  # Compatibility field: maps are never frozen by saving.
        self.navigation_text=None;self.last_path_signature=None;self.last_target_bounds=None
        self.restore_checkpoint(run)
        self.closed = threading.Event()
        self.commands = queue.Queue()
        self.query_result = None
        self.query_error = ''
        self.received_commands = []
        self.state = 'map_reloaded' if self.saved else 'waiting_for_inputs'
        self.path_pubs = {name:self.create_publisher(RosPath, '/'+name, 10)
                          for name in ('global_path','local_path','action_path')}
        self.status_pub = self.create_publisher(String, '/dualmap_sim/status', 10)
        self.target_pub = self.create_publisher(String, '/dualmap_sim/target', 10)
        self.pose_sub = self.create_subscription(Odometry, '/dualmap_sim/input/camera_pose', self.on_pose, 10)
        self.base_sub = self.create_subscription(PoseStamped,
            '/robot1/sim_base_pose' if self.pose_source=='simulation' else '/robot1/base_pose',self.on_base,10)
        self.subs = [message_filters.Subscriber(self, t, '/dualmap_sim/input/'+name)
                     for t,name in [(Image,'rgb'),(Image,'depth'),(Odometry,'camera_pose')]]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.subs, 20, .001)
        self.sync.registerCallback(self.on_data)
        self.cmd_sub = self.create_subscription(String, '/dualmap_sim/command', self.on_command, 10)
        self.query_sub = self.create_subscription(String, '/dualmap_sim/query', lambda m:self.commands.put(('query',m.data)), 10)
        if self.saved:self.export()
        self.timer = self.create_timer(.5, self.publish_status)
        self.worker = threading.Thread(target=self.loop, name='dualmap-owner', daemon=True)
        self.worker.start()
        print('DUALMAP_MAPPER_READY', flush=True)

    def configure(self, explicit=False):
        run = self.run_dir
        overrides = [
            'dataset_name=sim', f'scene_id={SCENE}', f'output_path={run}/mapping',
            f'map_save_path={run}/map', 'use_rerun=false','use_rviz=false',
            'use_parallel=true','use_end_process=false','run_local_mapping_only=false',
            'preload_global_map=false','preload_layout=false',
            'save_local_map=false','save_global_map=true','save_layout=true',
            'use_fastsam=true','visualize_detection=false','save_detection=false',
            f'config_file_path={self.session_dir}/actions.yaml','floor_height=0.0','robot_height=0.30',
            'time_threshold=0.65','pose_threshold=0.08','rotation_threshold=4',
            'stable_num=5','active_window_size=10','filter_ceiling=true',
            'use_remove_sharp_turns=false',
        ]
        with initialize_config_dir(config_dir='/workspace/DualMap/config', version_base=None):
            cfg = compose(config_name='runner_ros', overrides=overrides)
        checkpoint=checkpoint_directory(run)
        if checkpoint is not None:
            cfg.preload_path=str(checkpoint/'map')
            cfg.preload_global_map=bool(list((checkpoint/'map').glob('*.pkl')))
            cfg.preload_layout=(checkpoint/'map/layout.pcd').exists()
        elif not explicit and os.environ.get('DUALMAP_PRELOAD_DIR'):
            cfg.preload_global_map=True;cfg.preload_layout=True
            cfg.preload_path=os.environ['DUALMAP_PRELOAD_DIR']
        elif list((run/'map').glob('*.pkl')) and (run/'map/layout.pcd').exists():
            cfg.preload_global_map=True;cfg.preload_layout=True;cfg.preload_path=str(run/'map')
        (run/'resolved-dualmap.yaml').write_text(OmegaConf.to_yaml(cfg,resolve=True))
        return cfg

    @staticmethod
    def pose_matrix(msg):
        p,q=msg.pose.pose.position,msg.pose.pose.orientation
        t=np.eye(4)
        t[:3,:3]=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
        t[:3,3]=[p.x,p.y,p.z]
        return t

    def on_pose(self,msg):
        if msg.header.frame_id=='map': self.pose=self.pose_matrix(msg)

    def on_base(self,msg):
        if msg.header.frame_id!='map':return
        p,q=msg.pose.position,msg.pose.orientation
        matrix=np.eye(4);matrix[:3,:3]=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
        matrix[:3,3]=[p.x,p.y,p.z];self.base_pose=matrix

    def on_data(self,rgb,depth,pose):
        if pose.header.frame_id!='map': return
        self.pairs+=1
        self.latest=(rgb,depth,pose)

    def on_command(self,msg):
        self.commands.put((msg.data,''))

    def publish_status(self):
        d=dict(state=self.state,frames=self.frames,input_pairs=self.pairs,errors=self.errors,
               frozen=self.frozen,scanning=self.scanning,geometry_points=len(self.geometry.points),local_objects=(len(self.core.local_map_manager.local_map) if self.core is not None else 0),
               global_objects=(len(self.core.global_map_manager.global_map) if self.core is not None else 0),query=self.query_result,query_error=self.query_error,
               run=str(self.run_dir),pose_source=self.pose_source,truth_input=self.pose_source=='simulation',
               segmentation={},map_id=self.run_dir.name,transitioning=self.transitioning,
               geometry_voxel_m=self.geometry.voxel,geometry_limit=self.geometry.limit,
               geometry_stride=self.geometry.stride,saved=self.saved,dirty=self.dirty,saved_frames=self.saved_frames,
               snapshot_version=self.snapshot_version,online_backend='DualMap parallel_process',
               processed_frames=self.core.processed_frame_id if self.core is not None else -1,
               pending_updates=self.core.detection_results_queue.unfinished_tasks if self.core is not None else 0)
        if rclpy.ok():self.status_pub.publish(String(data=json.dumps(d,ensure_ascii=False)))
        atomic_json(self.session_dir/'mapper-status.json',d)

    def loop(self):
        while not self.closed.is_set():
            try:
                try:
                    command,value=self.commands.get_nowait()
                except queue.Empty:
                    command=None
                if command:
                    self.received_commands.append(dict(command=command,value=value,wall=time.time()))
                    if command=='query': self.plan(value)
                    elif command in ('save','freeze'): self.save_snapshot()
                    elif command=='reload': self.reload()
                    elif command=='export': self.export()
                    elif command.startswith('new:'):self.switch_map(create(self.workspace,command.split(':',1)[1]),new=True)
                    elif command.startswith('load:'):self.switch_map(resolve(self.workspace,command.split(':',1)[1]))
                    elif command=='scan':self.resume_scanning()
                    elif command=='pause':self.pause_scanning()
                    elif command=='cancel':self.cancel_navigation()
                data=self.latest
                if self.core.mapping_error:raise RuntimeError(self.core.mapping_error)
                if self.scanning and data:
                    rgb,depth,pose=data
                    stamp=rgb.header.stamp.sec+rgb.header.stamp.nanosec*1e-9
                    if stamp!=self.last_stamp:
                        self.last_stamp=stamp
                        matrix=self.pose_matrix(pose)
                        if self.core.check_keyframe(stamp,matrix):
                            color=np.frombuffer(rgb.data,np.uint8).reshape(rgb.height,rgb.step)[:,:rgb.width*3].reshape(rgb.height,rgb.width,3).copy()
                            z=np.frombuffer(depth.data,np.float32).reshape(depth.height,depth.step//4)[:,:depth.width].copy()
                            inp=DataInput(idx=self.core.get_keyframe_idx(),time_stamp=stamp,
                                color=color,depth=z[:,:,None],intrinsics=np.array([[rgb.width/2,0,(rgb.width-1)/2],[0,rgb.width/2,(rgb.height-1)/2],[0,0,1]]),
                                pose=matrix,color_name=str(stamp))
                            self.geometry.add(color,z,matrix,inp.intrinsics)
                            self.state='mapping'
                            self.core.navigation_pose=self.base_pose
                            self.core.parallel_process(inp)
                            self.frames+=1;self.dirty=True
                            self.capture_native_path()
                            if time.monotonic()-self.last_export>1.:
                                with self.core.map_lock:self.export()
                self.closed.wait(.05)
            except Exception as exc:
                self.errors+=1;self.scanning=False
                self.state='error: '+str(exc)
                traceback.print_exc()
                self.publish_path([], 'action_path')
                self.closed.wait(.5)

    def export_instances(self,color,stamp,frame):
        classes=self.core.visualizer.obj_classes.get_classes_arr()
        entries=[]
        for obs in self.display_observations:
            obj=next((o for o in self.core.local_map_manager.local_map
                      if o.get_latest_observation() is obs),None)
            uid=obj.uid if obj is not None else getattr(obs,'matched_obj_uid',None) or obs.uid
            entries.append(dict(uid=str(uid),label=classes[obs.class_id],mask=obs.mask,
                                xyxy=obs.xyxy,confidence=obs.conf))
        image,records=render_instances(color,entries,self.instances)
        ok,jpeg=cv2.imencode('.jpg',image[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
        if ok:
            temporary=self.run_dir/'instances.tmp.jpg'
            temporary.write_bytes(jpeg.tobytes());temporary.replace(self.run_dir/'instances.jpg')
        self.instances.save()
        self.segmentation_status=dict(frame=int(frame),sensor_stamp=float(stamp),wall_time=time.time(),
                                      instances=records,count=len(records),source='DualMap native observation masks')
        atomic_json(self.run_dir/'instances.json',self.segmentation_status)

    def switch_map(self, destination, new=False):
        # Keep each map independent. Preserve unsaved observations before leaving.
        if self.dirty and self.frames:
            self.save_snapshot()
        previous=self.run_dir
        self.scanning=False;self.transitioning=True;self.state='creating_map' if new else 'loading_map'
        for name in ('global_path','local_path','action_path'):self.publish_path([],name)
        self.target_pub.publish(String(data='null'))
        self.query_result=None
        self.publish_status()
        self.core.drain_updates()
        self.core.stop_threading()
        self.core=None
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        try:
            self.initialize_map(destination)
        except Exception:
            self.initialize_map(previous)
            raise
        finally:
            self.transitioning=False
        write_json(self.session_dir/'active-map.json',dict(id=self.run_dir.name))
        self.state='new_map_ready' if new else 'map_reloaded'
        self.publish_status()

    def new_geometry(self,destination):
        path=destination/'geometry-config.json'
        if path.exists():
            config=validate_patch(DEFAULTS,dict(mapping=json.loads(path.read_text())))['mapping']
        else:
            config=load_settings(self.workspace/'map-settings.json')['mapping']
            # Frozen legacy maps load their stored geometry and stay untouched.
            if not (destination/'map-session.json').exists():write_json(path,config)
        return ObservedGeometry(**config)

    def initialize_map(self, destination):
        self.run_dir=destination
        self.cfg=self.configure(explicit=True)
        self.core=Dualmap(self.cfg)
        self.geometry=self.new_geometry(destination)
        self.instances=InstanceRegistry(destination/'instance-ids.json')
        self.frames=0;self.last_stamp=None;self.latest=None;self.display_observations=[]
        self.segmentation_status={};self.query_result=None;self.query_error='';self.last_export=0.
        self.saved=False;self.dirty=False;self.saved_frames=0;self.snapshot_version=None;self.frozen=False
        self.navigation_text=None;self.last_path_signature=None;self.last_target_bounds=None
        self.restore_checkpoint(destination)
        with self.core.map_lock:self.export()

    def restore_checkpoint(self,destination):
        checkpoint=checkpoint_directory(destination)
        source=checkpoint or (Path(str(self.cfg.preload_path)).parent if self.cfg.preload_global_map else destination)
        if (source/'geometry.npz').exists():
            self.geometry.load(source/'geometry.npz');self.frames=self.geometry.frames
            self.core.keyframe_counter=self.frames;self.core.curr_frame_id=self.frames
        if checkpoint is not None:
            self.frames=restore_runtime(self.core,checkpoint/'runtime-state.pkl')
            if (checkpoint/'instance-ids.json').exists():
                self.instances=InstanceRegistry(checkpoint/'instance-ids.json')
                self.instances.path=destination/'instance-ids.json'
            self.snapshot_version=checkpoint.name
        self.saved=checkpoint is not None or bool(self.cfg.preload_global_map)
        self.saved_frames=self.frames if self.saved else 0
        self.cfg.preload_layout=False

    def pause_scanning(self):
        self.scanning=False;self.core.drain_updates()
        self.state='scan_paused'
        with self.core.map_lock:self.export()

    def resume_scanning(self):
        # First edit of a legacy map gets an immutable baseline before any fusion.
        if self.saved and self.snapshot_version is None:self.save_snapshot()
        self.cancel_navigation()
        self.scanning=True;self.state='mapping'

    def cancel_navigation(self):
        self.query_error=''
        self.navigation_text=None;self.query_result=None;self.last_path_signature=None;self.last_target_bounds=None
        self.core.cancel_navigation()
        for name in ('global_path','local_path','action_path'):self.publish_path([],name)
        self.target_pub.publish(String(data='null'))

    def save_snapshot(self):
        if self.frames==0:raise ValueError('空地图尚无观测可保存')
        was_scanning=self.scanning;self.state='saving_snapshot'
        self.publish_status();self.core.drain_updates()
        with self.core.map_lock:
            self.export()
            manifest=save_checkpoint(self.run_dir,self.core,self.frames,dict(
                geometry_points=len(self.geometry.points),pose_source=self.pose_source,scene=SCENE))
            self.saved=True;self.dirty=False;self.saved_frames=self.frames;self.snapshot_version=manifest['version']
        self.scanning=was_scanning;self.state='mapping' if was_scanning else 'snapshot_saved'
        return manifest

    def finalize(self):
        # Compatibility for old callers; a save no longer ends native tracking.
        return self.save_snapshot()

    def reload(self):
        self.switch_map(self.run_dir)

    def publish_path(self,points,name,stamp=None):
        msg=RosPath()
        msg.header.frame_id='map'
        msg.header.stamp=stamp or self.get_clock().now().to_msg()
        for xyz in points:
            p=PoseStamped(header=msg.header)
            p.pose.position.x,p.pose.position.y,p.pose.position.z=map(float,xyz)
            p.pose.orientation.w=1.
            msg.poses.append(p)
        self.path_pubs[name].publish(msg)

    def plan(self,text):
        if self.base_pose is None:raise RuntimeError('No robot base pose')
        if not text.strip():raise ValueError('Empty query')
        self.state='planning';self.navigation_text=text;self.last_path_signature=None;self.query_error=''
        self.publish_path([], 'action_path')
        try:
            self.core.request_navigation(text,self.base_pose)
        except ValueError as exc:
            self.query_error=str(exc)
            self.cancel_failed_query()
            return False
        if not self.capture_native_path():
            self.query_error='原生规划暂无可达路径；可继续移动扫描后重新查询'
            self.cancel_failed_query()
            return False
        self.state='mapping' if self.scanning else 'path_ready'
        return True

    def cancel_failed_query(self):
        message=self.query_error
        self.cancel_navigation()
        self.query_error=message;self.state='navigation_unavailable'
        self.publish_status()

    def capture_native_path(self):
        if not self.navigation_text:return False
        with self.core.map_lock:
            gm,lm=self.core.global_map_manager,self.core.local_map_manager
            candidates=[obj for obj in gm.global_map if obj.nav_goal]
            if self.core.curr_local_path is not None:
                local=[obj for obj in lm.local_map if obj.nav_goal]
                if local:candidates=local
            if not candidates or self.core.action_path is None:
                self.publish_path([], 'action_path');self.target_pub.publish(String(data='null'))
                self.query_result=None;self.last_path_signature=None
                return False
            target=candidates[0];points=np.asarray(target.pcd.points)
            if not len(points):return False
            bounds=[points.min(axis=0).tolist(),points.max(axis=0).tolist()]
            action=np.asarray(self.core.action_path,dtype=float)
            if action.ndim!=2 or len(action)<2 or not np.isfinite(action).all():return False
            # Do not stop/replan Go2 for sub-centimetre numeric noise in a box.
            signature=(str(target.uid),np.round(action,3).tobytes(),np.round(bounds,1).tobytes())
            if signature==self.last_path_signature:return True
            self.last_path_signature=signature
            stamp=self.get_clock().now().to_msg()
            stamp_ns=max(stamp.sec*1000000000+stamp.nanosec,getattr(self,'last_path_stamp',-1)+1)
            stamp.sec,stamp.nanosec=divmod(stamp_ns,1000000000);self.last_path_stamp=stamp_ns
            classes=self.core.visualizer.obj_classes.get_classes_arr()
            result=dict(text=self.navigation_text,label=classes[target.class_id],uid=str(target.uid),
                score=float(gm.global_candidate_score),center=target.pcd.get_axis_aligned_bounding_box().get_center().tolist(),
                bounds=bounds,global_path=np.asarray(self.core.curr_global_path).tolist(),
                local_path=np.asarray(self.core.curr_local_path).tolist() if self.core.curr_local_path is not None else [],
                action_path=action.tolist(),planner='DualMap native parallel online global/local navigation',
                truth_input=self.pose_source=='simulation',pose_source=self.pose_source,online=True,path_stamp_ns=stamp_ns)
            self.query_result=result;atomic_json(self.run_dir/'query-result.json',result)
            self.target_pub.publish(String(data=json.dumps(result)))
            for path,name in [(self.core.curr_global_path,'global_path'),(self.core.curr_local_path,'local_path'),(action,'action_path')]:
                self.publish_path(path if path is not None else [],name,stamp=stamp)
            return True

    def export(self):
        gm,lm=self.core.global_map_manager,self.core.local_map_manager
        objects=[('global',o) for o in gm.global_map]+[('local',o) for o in lm.local_map]
        classes=self.core.visualizer.obj_classes.get_classes_arr()
        points=[];colors=[];records=[]
        for layer,obj in objects:
            p=np.asarray(obj.pcd.points)
            c=np.asarray(obj.pcd.colors)
            if len(p)==0: continue
            step=max(1,len(p)//2500)
            points.append(p[::step]);colors.append(c[::step] if len(c)==len(p) else np.full_like(p[::step],.6))
            box=obj.pcd.get_axis_aligned_bounding_box()
            number=self.instances.identify(obj.uid)
            records.append(dict(uid=str(obj.uid),label=classes[obj.class_id],instance_id=number,
                display_name=f'{classes[obj.class_id]} #{number:03d}',color=list(self.instances.color(obj.uid)),layer=layer,
                observations=int(obj.observed_num),points=len(p),center=box.get_center().tolist(),
                bounds=[box.get_min_bound().tolist(),box.get_max_bound().tolist()],features=int(np.asarray(obj.clip_ft).size)))
        layout=self.core.detector.get_layout_pointcloud()
        p=np.asarray(layout.points).copy()
        step=max(1,len(p)//20000)
        temp=self.run_dir/'cloud.tmp.npz'
        np.savez_compressed(temp,points=np.concatenate(points).astype(np.float32) if points else np.zeros((0,3),np.float32),
            colors=np.concatenate(colors).astype(np.float32) if colors else np.zeros((0,3),np.float32),layout=p[::step].astype(np.float32))
        temp.replace(self.run_dir/'cloud.npz')
        self.geometry.save(self.run_dir/'geometry.npz')
        self.instances.save()
        atomic_json(self.run_dir/'objects.json',dict(frames=self.frames,objects=records,layout_points=len(p),global_map=bool(gm.global_map)))
        self.last_export=time.monotonic()

    def close(self):
        self.closed.set()
        self.worker.join(timeout=15)
        self.scanning=False
        self.core.drain_updates()
        if self.dirty and self.frames:self.save_snapshot()
        self.core.stop_threading()
        atomic_json(self.run_dir/'mapper-commands.json',self.received_commands)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    args,ros_args=parser.parse_known_args()
    rclpy.init(args=ros_args)
    node=Mapper(args.run)
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__': main()
