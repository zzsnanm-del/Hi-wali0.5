"""Replay stored RGB-D through real models/native online mapping; no robot service."""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.append('/opt/venv/lib/python3.10/site-packages')
import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from scipy.spatial.transform import Rotation
from dualmap_node import Mapper
from map_catalog import create
from online_checkpoint import checkpoint_directory

root=Path('/task');output=root/'tests/online-update';output.mkdir(parents=True,exist_ok=True)
sandbox=output/('replay-'+time.strftime('%Y%m%d_%H%M%S'))
legacy=root/'maps/map-20261019_104059-124b24'
copied=sandbox/'maps/legacy';copied.parent.mkdir(parents=True)
shutil.copytree(legacy,copied,ignore=shutil.ignore_patterns('checkpoints','logs','mapping'))
session=sandbox/'runs/replay';session.mkdir(parents=True)
(session/'active-map.json').write_text('{"id":"legacy"}')
(session/'actions.yaml').write_text('calculate_path: false\nget_goal_mode: inquiry\ninquiry_sentence: chair\ntrigger_find_next: false\n')
original_hash={str(p.relative_to(legacy)):hashlib.sha256(p.read_bytes()).hexdigest() for p in legacy.rglob('*') if p.is_file()}
fixture=Path('/workspace/reference-capture');poses=np.loadtxt(fixture/'traj.txt').reshape(-1,4,4)
meta=json.loads((fixture/'split.json').read_text());index=173
rgb=cv2.cvtColor(cv2.imread(str(fixture/'results'/f'frame{index:06d}.jpg')),cv2.COLOR_BGR2RGB)
depth=cv2.imread(str(fixture/'results'/f'depth{index:06d}.png'),cv2.IMREAD_UNCHANGED).astype(np.float32)/meta['depth_scale']
pose=poses[index];q=Rotation.from_matrix(pose[:3,:3]).as_quat()
report=dict(source='offline stored ReplicaCAD RGB-D replay, given camera pose; no running robot',fixture_index=index)
rclpy.init();node=Mapper(session)

def wait_for(predicate,description,timeout=90):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if node.errors:raise RuntimeError(node.state)
        if predicate():return
        time.sleep(.1)
    raise TimeoutError(description)

def command(name,value='',predicate=None):
    before=len(node.received_commands);node.commands.put((name,value))
    wait_for(lambda:len(node.received_commands)>before and (predicate is None or predicate()),name)

def feed(sequence):
    image=Image();image.height=rgb.shape[0];image.width=rgb.shape[1];image.encoding='rgb8';image.step=rgb.shape[1]*3;image.data=rgb.tobytes();image.header.stamp.sec=sequence
    z=Image();z.height=depth.shape[0];z.width=depth.shape[1];z.encoding='32FC1';z.step=depth.shape[1]*4;z.data=depth.tobytes();z.header.stamp=image.header.stamp
    odom=Odometry();odom.header.stamp=image.header.stamp;odom.header.frame_id='map'
    p=odom.pose.pose.position;p.x,p.y,p.z=map(float,pose[:3,3])
    r=odom.pose.pose.orientation;r.x,r.y,r.z,r.w=map(float,q)
    count=node.frames;node.on_data(image,z,odom)
    wait_for(lambda:node.frames==count+1 and node.core.detection_results_queue.unfinished_tasks==0,'frame')

try:
    initial=node.frames;report['initial_frames']=initial
    assert node.saved and not node.scanning and not node.frozen
    node.base_pose=np.eye(4);node.base_pose[:3,3]=[2.4,.4,.3]
    command('scan',predicate=lambda:node.scanning)
    report['legacy_baseline_snapshot']=node.snapshot_version
    assert checkpoint_directory(copied) is not None
    for i in range(1,4):feed(i)
    report['frames_before_snapshot']=node.frames
    command('save',predicate=lambda:node.saved_frames==node.frames and not node.dirty and node.scanning)
    first=node.snapshot_version;report['first_snapshot']=first
    assert node.core.mapping_thread.is_alive()
    local_ids={str(o.uid) for o in node.core.local_map_manager.local_map}
    report['local_objects_at_save']=len(local_ids)
    command('query','chair',predicate=lambda:bool(node.query_result) and node.query_result['text']=='chair')
    report['online_query']=dict(label=node.query_result['label'],path_points=len(node.query_result['action_path']),scanning=node.scanning)
    assert node.scanning
    for i in range(4,7):feed(i)
    report['frames_after_snapshot']=node.frames
    assert node.frames>node.saved_frames and node.dirty and node.core.mapping_thread.is_alive()
    command('pause',predicate=lambda:not node.scanning and node.state=='scan_paused')
    command('save',predicate=lambda:node.snapshot_version!=first and not node.dirty)
    saved_ids={str(o.uid) for o in node.core.global_map_manager.global_map+node.core.local_map_manager.local_map}
    saved_frames=node.frames
    before=len(node.received_commands);node.commands.put(('load:legacy',''))
    wait_for(lambda:len(node.received_commands)>before and node.state=='map_reloaded' and not node.transitioning,'reload')
    restored_ids={str(o.uid) for o in node.core.global_map_manager.global_map+node.core.local_map_manager.local_map}
    assert restored_ids==saved_ids and node.frames==saved_frames and not node.scanning
    report['ids_restored']=len(restored_ids);report['reloaded_frames']=node.frames
    command('scan',predicate=lambda:node.scanning);feed(7)
    report['frames_after_reload_resume']=node.frames
    command('pause',predicate=lambda:not node.scanning and node.state=='scan_paused')
    before=len(node.received_commands);node.commands.put(('new:独立空地图回归',''))
    wait_for(lambda:len(node.received_commands)>before and node.state=='new_map_ready' and not node.transitioning,'new map')
    assert node.frames==0 and not node.core.global_map_manager.global_map and not node.core.local_map_manager.local_map
    report['new_map_empty']=True
    command('scan',predicate=lambda:node.scanning)
    for i in range(8,16):feed(i)
    pose=poses[181];q=Rotation.from_matrix(pose[:3,:3]).as_quat()
    rgb=cv2.cvtColor(cv2.imread(str(fixture/'results/frame000181.jpg')),cv2.COLOR_BGR2RGB)
    depth=cv2.imread(str(fixture/'results/depth000181.png'),cv2.IMREAD_UNCHANGED).astype(np.float32)/meta['depth_scale']
    for i in range(16,36):feed(i)
    command('pause',predicate=lambda:not node.scanning and node.state=='scan_paused')
    report['fresh_online_frames']=node.frames
    report['fresh_global_objects']=len(node.core.global_map_manager.global_map)
    report['fresh_local_objects']=len(node.core.local_map_manager.local_map)
    assert report['fresh_global_objects']>0,'native global map did not mature without end_process'
    command('save',predicate=lambda:node.saved and not node.dirty)
    report['mapper_errors']=node.errors
    report['original_map_files_unchanged']=all((legacy/name).exists() and hashlib.sha256((legacy/name).read_bytes()).hexdigest()==digest for name,digest in original_hash.items())
    assert report['original_map_files_unchanged']
    report['native_parallel_backend']=node.cfg.use_parallel
    report['passed']=True
finally:
    node.close();node.destroy_node();rclpy.shutdown()
    report['sandbox']=str(sandbox)
    (output/'integration.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print('ONLINE_INTEGRATION_RESULT '+json.dumps(report,ensure_ascii=False),flush=True)
