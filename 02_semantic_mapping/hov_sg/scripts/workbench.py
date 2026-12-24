"""Independent Go2 sensor/control workbench. HOV-SG inference lives in another container."""
import json,math,socket,threading,time,uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from map_settings import DEFAULTS,validate,load as load_settings,maps,resolve_map
import cv2
import numpy as np
from PIL import Image
import viser
from viewer_compat import install
install()
from scene_mesh import make_viewer
from robot_config import active_robot,locomotion_mode
from scene_config import scene_config,scene_id
from point_tiles import PointTiles
from observed_geometry import ObservedGeometry
from osmo360_real2sim.transport import send_packet,recv_packet
ROOT=Path('/task');STATE=ROOT/'state';WEB=ROOT/'web'
MAP_TO_HAB=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]],float)
def atomic(path,data):
 path=Path(path);p=path.with_name(path.name+'.'+str(time.time_ns())+'.tmp');p.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False));p.replace(path)
def read(path,default=None):
 try:return json.loads(Path(path).read_text())
 except (OSError,ValueError):return default

def model_command(data):
 p=STATE/'model-commands';p.mkdir(exist_ok=True);atomic(p/(str(time.time_ns())+'-'+uuid.uuid4().hex[:6]+'.json'),data)

class Workbench:
 def __init__(self):
  self.lock=threading.RLock();self.state={};self.jpeg=b'';self.depth=None;self.updated=0.;self.drive=(0.,0.,0.);self.drive_until=0.;self.following=False;self.path=None;self.path_index=0;self.recording=None;self.record_frames=0;self.capture_last=0.;self.reason='waiting_for_camera';self.error='';self.graph_stamp=0.;self.cloud_stamp=0.;self.query_stamp=0.;self.plan_stamp=0.;self.seen_plan=None
  self.preview_io_lock=threading.Lock();self.preview_fusion=ObservedGeometry(voxel=.02,limit=600000,stride=2);self.preview_generation=0;self.preview_task=None;self.preview_wake=threading.Event();self.preview_error=''
  self.settings=load_settings(STATE/'map-settings.json');self.settings_revision=0;self.applied_revision=-1
  self.map_point_size=self.settings['display']['point_size'];self.cloud_handle=None;self.cloud_data=None;self.displayed_points=0;self.nav_handle=None;self.inventory_time=0.;self.inventory=[];self.datasets=[];self.view_mode='saved';self.preview_points=np.empty((0,3),np.float32);self.preview_colors=np.empty((0,3),np.float32);self.preview_stamp=0;self.preview_applied=-1
  self.show_object_labels=self.settings['display']['labels'];self.labels_last=None;self.object_labels=[];self.room_labels=[];self.candidate_labels=[];self.instance_label_scale_applied=None;self.map_target=None
  if read(STATE/'view-mode.json',{}).get('mode')=='scan':
   capture=read(STATE/'current-capture.json',{})
   if capture.get('physical_scene')==scene_id():self.restore_scan(capture)
  self.world=viser.ViserServer(host='0.0.0.0',port=18981,label=scene_config()['label']+' / Go2')
  self.map=viser.ViserServer(host='0.0.0.0',port=18980,label='HOV-SG / native hierarchy')
  self.point_tiles=PointTiles(self.map);self.map_stream_last=0.;self.robot_pose_handle=None;self.robot_label_handle=None
  # Keep sensor RPC active while the large static scene is prepared.
  threading.Thread(target=self.preview_worker,daemon=True).start()
  threading.Thread(target=self.capture,daemon=True).start()
  self.update_robot=make_viewer(self.world,active_robot()['scene']);self.update_robot.configure(self.settings['world']);self.world_settings_applied=dict(self.settings['world']);self.world_last_update=0.;self.world_view_error='';self.world_route=None;self.world_target=None;self.world_has_plan=False
  self.map.scene.set_up_direction('+z')
  for server in (self.map,self.world):server.scene.set_background_image(np.full((2,2,3),[8,12,20],dtype=np.uint8))
  @self.map.on_client_connect
  def connect_map(client):
   client.camera.position=(14.,-16.,17.);client.camera.look_at=(10.,-2.,.5);client.camera.up_direction=(0.,0.,1.);client.gui.main_panel.minimize()
  @self.world.on_client_connect
  def connect_world(client):self.update_robot.set_camera(client);client.gui.main_panel.minimize()
  threading.Thread(target=self.visualize,daemon=True).start()
 def restore_scan(self,capture):
  folder=ROOT/'data/val'/capture['scene']
  if not folder.resolve().is_relative_to((ROOT/'data/val').resolve()) or not (folder/'rgb').is_dir():raise ValueError('扫描数据不存在')
  self.recording=None;self.preview_generation+=1;self.preview_task=None;self.preview_fusion=ObservedGeometry(voxel=.02,limit=600000,stride=2)
  cache=folder/'preview.npz'
  if cache.exists():self.preview_fusion.load(cache)
  self.preview_points=self.preview_fusion.points.copy();self.preview_colors=self.preview_fusion.colors.astype(np.float32)/255.;self.preview_stamp+=1;self.record_frames=len(list((folder/'rgb').glob('*.jpg')));self.view_mode='scan';self.settings_revision+=1
  meta=STATE/'graph-display.json';self.graph_stamp=meta.stat().st_mtime if meta.exists() else 0.
  atomic(STATE/'current-capture.json',{**capture,'frames':self.record_frames});atomic(STATE/'view-mode.json',dict(mode='scan'))
 def save_scan(self,name=''):
  capture=read(STATE/'current-capture.json',{})
  if capture.get('physical_scene')!=scene_id():raise ValueError('扫描所属场景与当前世界不一致，请新建地图')
  folder=ROOT/'data/val'/capture['scene'];frames=len(list((folder/'rgb').glob('*.jpg')))
  if not frames:raise ValueError('请先采集至少一帧再保存')
  capture.update(name=str(name).strip()[:64] or capture['name'],frames=frames)
  with self.preview_io_lock:self.preview_fusion.save(folder/'preview.npz')
  atomic(folder/'capture-info.json',capture);atomic(STATE/'current-capture.json',capture)
  directory=ROOT/'maps/drafts'/capture['scene'];directory.mkdir(parents=True,exist_ok=True)
  previous=read(directory/'map-info.json',{})
  atomic(directory/'map-info.json',{**capture,'kind':'draft','created':previous.get('created',time.time()),'updated':time.time()})
  atomic(STATE/'view-mode.json',dict(mode='scan'));self.inventory_time=0.;self.reason='scan_saved'
 def zero(self):
  if self.following and hasattr(self,'follow_info'):atomic(STATE/'navigation-result.json',dict(arrived=False,status='stopped',**self.follow_info))
  self.drive=(0.,0.,0.);self.drive_until=0.;self.following=False
 def command(self,data):
  with self.lock:
   command=data.get('command')
   if command in ('query','plan','follow'):
    model=read(STATE/'model-status.json',{})
    if model.get('state') in ('building_graph','loading_graph','querying') or list((STATE/'model-commands').glob('*.json')):raise ValueError('模型忙碌，请等待当前任务完成')
   if command=='settings':
    updated={g:dict(v) for g,v in self.settings.items()}
    for group in ('display','mapping','world'):
     if group in data:updated[group].update(validate(group,data[group]))
    if updated['display']['min_height']>=updated['display']['max_height']:raise ValueError('最低高度必须小于最高高度')
    atomic(STATE/'map-settings.json',updated);self.settings=updated;self.settings_revision+=1
    self.map_point_size=updated['display']['point_size'];self.show_object_labels=updated['display']['labels']
   elif command=='scene_preference':
    scene=data.get('scene');options=read(WEB/'scene-options/scenes.json',[])
    if scene not in {r['id'] for r in options}:raise ValueError('未知候选场景')
    atomic(STATE/'scene-choice.json',dict(scene=scene,selected=time.time(),active_scene_unchanged=True))
   elif command=='world_camera_reset':self.update_robot.reset_camera()
   elif command=='point_size':
    self.command(dict(command='settings',display=dict(point_size=float(data['size']))))
   elif command=='labels':self.command(dict(command='settings',display=dict(labels=bool(data['show']))))
   elif command=='stop':self.zero();self.reason='stopped'
   elif command=='locomotion_mode':
    if self.recording is not None or self.following or any(abs(x)>1e-6 for x in self.drive) and time.monotonic()<self.drive_until:raise ValueError('请先停止移动、扫描与路径执行，再切换行走策略')
    mode=data.get('mode')
    if mode not in ('pie','legacy'):raise ValueError('未知行走策略')
    if time.monotonic()-self.updated>1:raise ValueError('请等待机器人连接')
    self.zero();atomic(STATE/'locomotion-mode.json',dict(mode=mode));self.reason='stopped'
   elif command=='drive':
    v,vy,w=float(data.get('v',0)),float(data.get('vy',0)),float(data.get('w',0))
    if not all(math.isfinite(x) for x in (v,vy,w)):raise ValueError('无效速度')
    if self.following:self.zero()
    mode=locomotion_mode()
    self.following=False;self.drive=(float(np.clip(v,-.2,.8 if mode=='pie' and abs(vy)<1e-6 else .35)),float(np.clip(vy,-.2,.2)),float(np.clip(w,-.6,.6)));self.drive_until=time.monotonic()+.35;self.reason='manual_drive'
   elif command in ('new_map','record','build','load_map','save_map'):
    model=read(STATE/'model-status.json',{})
    pending=list((STATE/'model-commands').glob('*.json'))
    if model.get('state') in ('building_graph','loading_graph','querying') or pending:raise ValueError('模型正在处理任务，请等待完成，或先取消构建')
    self.zero()
    if command=='new_map':
     self.recording=None;name='go2-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:4]
     folder=ROOT/'data/val'/name
     for kind in ('rgb','depth','pose'):(folder/kind).mkdir(parents=True)
     atomic(STATE/'current-capture.json',dict(scene=name,name=str(data.get('name','')).strip()[:64] or name,frames=0,physical_scene=scene_id(),pose_source='Go2 simulation truth camera pose'))
     self.preview_generation+=1;self.preview_task=None;self.preview_fusion=ObservedGeometry(voxel=.02,limit=600000,stride=2);self.inventory_time=0.;self.record_frames=0;self.view_mode='scan';self.preview_points=np.empty((0,3),np.float32);self.preview_colors=np.empty((0,3),np.float32);self.preview_stamp+=1;self.settings_revision+=1;self.reason='new_map_ready';atomic(STATE/'view-mode.json',dict(mode='scan'));atomic(folder/'capture-info.json',read(STATE/'current-capture.json',{}))
     atomic(STATE/'planned-route.json',dict(path=[]));atomic(STATE/'query-result.json',dict(candidates=[]))
    elif command=='record':
     capture=read(STATE/'current-capture.json',{})
     if not capture:self.command(dict(command='new_map',name=data.get('name','')));capture=read(STATE/'current-capture.json',{})
     if capture.get('physical_scene')!=scene_id():raise ValueError('扫描所属场景不同，请新建地图')
     self.recording=ROOT/'data/val'/capture['scene'];self.record_frames=int(capture.get('frames',0));self.view_mode='scan';self.settings_revision+=1;self.reason='recording'
    elif command=='build':
     capture=read(STATE/'current-capture.json',{});scene=str(data.get('scene') or '')
     if not scene or not all(c.isalnum() or c in '_-' for c in scene):raise ValueError('请明确选择需要构建的 RGB-D 数据集')
     dataset_info=read(ROOT/'data/val'/scene/'capture-info.json',{})
     if dataset_info.get('physical_scene','hssd-105515301-173104305')!=scene_id():raise ValueError('数据集属于其他物理场景，请选择当前场景扫描')
     count=len(list((ROOT/'data/val'/scene/'rgb').glob('*')))
     if count<max(10,self.settings['mapping']['skip_frames']*2+1):raise ValueError('采集帧不足，请继续扫描或减小跳帧间隔；至少保留 3 个处理视角')
     self.recording=None;atomic(STATE/'planned-route.json',dict(path=[]))
     model_command(dict(type='build',scene=scene,settings=self.settings['mapping'],name=str(data.get('name') or (capture.get('name') if scene==capture.get('scene') else None) or scene)[:64]));self.reason='building_graph';self.inventory_time=0.
    elif command=='load_map':
     entry=next((m for m in maps(ROOT) if m['id']==data.get('map_id')),None)
     if not entry:raise ValueError('地图不存在')
     if entry.get('physical_scene')!=scene_id():raise ValueError('地图属于其他物理场景，已保留；请切换到对应场景后加载')
     self.recording=None
     if entry.get('kind')=='draft':
      self.restore_scan(read(Path(entry['path'])/'map-info.json',{}));self.reason='scan_loaded'
     else:
      resolve_map(ROOT,entry['id']);model_command(dict(type='load',map_id=entry['id']));self.reason='loading_map';self.view_mode='saved';self.graph_stamp=0.;atomic(STATE/'view-mode.json',dict(mode='saved'))
     atomic(STATE/'planned-route.json',dict(path=[]));atomic(STATE/'query-result.json',dict(candidates=[]))
    elif command=='save_map':
     if self.view_mode=='scan':self.save_scan(data.get('name',''))
     else:
      active=read(STATE/'active-graph.json',{});directory=Path(active.get('path',''))
      if not directory.is_relative_to(ROOT/'maps') or not (directory/'graph').exists():raise ValueError('请先扫描或构建地图')
      meta=read(directory/'map-info.json',{});meta.update(name=str(data.get('name','')).strip()[:64] or meta.get('name',directory.name));atomic(directory/'map-info.json',meta);self.inventory_time=0.;self.reason='map_saved'
   elif command=='pause_record':self.zero();self.recording=None;self.reason='capture_saved'
   elif command=='cancel_build':
    if read(STATE/'model-status.json',{}).get('state')!='building_graph':raise ValueError('当前没有正在运行的构建')
    atomic(STATE/'cancel-build',dict(requested=time.time()));self.reason='cancelling_build'
   elif command=='query':
    if self.view_mode=='scan':raise ValueError('请先完成本次构建或加载历史地图，再进行语义导航')
    self.zero();atomic(STATE/'planned-route.json',dict(path=[]));atomic(STATE/'query-result.json',dict(candidates=[]));model_command(dict(type='query',object=data.get('object',''),room=data.get('room',''),language=bool(data.get('language',False))))
   elif command=='plan':
    if self.view_mode=='scan':raise ValueError('请先构建或加载语义地图')
    self.zero();atomic(STATE/'planned-route.json',dict(path=[]));model_command(dict(type='plan',object_id=str(data['object_id'])));self.reason='planning'
   elif command=='follow':
    plan=read(STATE/'planned-route.json',{})
    if not plan.get('path'):raise ValueError('请先选择目标并规划路径')
    p=np.array(plan['path'],float)
    if len(p)<2 or not np.isfinite(p).all():raise ValueError('路径无效')
    if time.monotonic()-self.updated>1:raise ValueError('机器人位姿已过期')
    pos=np.array(self.state['truth_base_pose'])[:2,3]
    if np.linalg.norm(p[0,:2]-pos)>.8:raise ValueError('机器人已离开路径起点，请重新规划')
    self.path=p;self.path_index=1;self.following=True;self.follow_started=time.monotonic();self.reason='following'
    self.follow_info=dict(plan_id=plan['id'],target_id=plan['target_id'],target_name=plan['target_name']);self.follow_last_xy=pos.copy();self.follow_travelled=0.
    atomic(STATE/'navigation-result.json',dict(arrived=False,status='following',**self.follow_info))
   else:raise ValueError('未知操作')
 def velocity(self):
  if time.monotonic()-self.updated>1:return 0.,0.,0.
  v,vy,w=self.drive if time.monotonic()<self.drive_until else (0.,0.,0.)
  if self.following:
   vy=0.;base=np.array(self.state['truth_base_pose']);xy=base[:2,3];yaw=math.atan2(base[1,0],base[0,0])
   self.follow_travelled+=float(np.linalg.norm(xy-self.follow_last_xy));self.follow_last_xy=xy.copy()
   while self.path_index<len(self.path)-1 and np.linalg.norm(self.path[self.path_index,:2]-xy)<.10:self.path_index+=1
   delta=self.path[self.path_index,:2]-xy;distance=np.linalg.norm(delta)
   if self.path_index==len(self.path)-1 and distance<.2:
    self.zero();self.reason='arrived';atomic(STATE/'navigation-result.json',dict(arrived=True,status='arrived',**self.follow_info,actual_travelled_m=self.follow_travelled,endpoint_error_m=float(distance),pose=xy.tolist(),target_path=self.path.tolist(),pose_source='simulation ground truth',seconds=time.monotonic()-self.follow_started));return 0.,0.,0.
   heading=math.atan2(delta[1],delta[0])-yaw;heading=math.atan2(math.sin(heading),math.cos(heading));w=float(np.clip(heading*1.2,-.4,.4));v=min(.3 if locomotion_mode()=='pie' else .2,max(.12,distance*.8)) if abs(heading)<.10 else 0.
  if v>0 and self.depth is not None:
   h,wid=self.depth.shape;z=self.depth[h//3:2*h//3,wid*2//5:wid*3//5];z=z[np.isfinite(z)&(z>.08)]
   if len(z)==0 or np.percentile(z,5)<max(.55,.35+.35*v):
    v=vy=w=0.;self.zero();self.reason='depth_stop'
    if hasattr(self,'follow_info'):atomic(STATE/'navigation-result.json',dict(arrived=False,status='depth_stop',**self.follow_info))
  return v,vy,w
 def capture(self):
  stream=None
  try:
   for attempt in range(120):
    try:stream=socket.create_connection(('127.0.0.1',15812),timeout=2);break
    except OSError:
     if attempt==119:raise
     time.sleep(.5)
   stream.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
   count=0;started=time.monotonic()
   while True:
    tick=time.monotonic()
    with self.lock:v,vy,w=self.velocity()
    send_packet(stream,dict(op='step',dt=1/12,command=[v,vy,0,w,0]));state,blobs=recv_packet(stream)
    if not state.get('ok') or len(blobs)<2:raise RuntimeError(state.get('error','相机流中断'))
    h,wid=int(state['height']),int(state['width']);rgb=np.frombuffer(blobs[0],np.uint8).reshape(h,wid,3);depth=np.frombuffer(blobs[1],np.float32).reshape(h,wid)
    ok,jpg=cv2.imencode('.jpg',rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,85]);count+=1
    with self.lock:
     self.state=state;self.depth=depth.copy();self.updated=time.monotonic()
     if ok:self.jpeg=jpg.tobytes()
     if self.reason=='waiting_for_camera':self.reason='ready'
     if self.recording is not None and tick-self.capture_last>.5:
      name=f'go2-{self.record_frames:06d}';Image.fromarray(rgb).save(self.recording/'rgb'/(name+'.jpg'),quality=95)
      depth_mm=np.where(np.isfinite(depth)&(depth>0)&(depth<20),depth*1000,0).astype(np.uint16);Image.fromarray(depth_mm).save(self.recording/'depth'/(name+'.png'))
      transform=MAP_TO_HAB@np.array(state['truth_camera_pose'])@np.diag([1.,-1.,-1.,1.]);np.savetxt(self.recording/'pose'/(name+'.txt'),transform.reshape(1,16),fmt='%.10f')
      self.record_frames+=1;self.capture_last=tick;atomic(STATE/'current-capture.json',{**read(STATE/'current-capture.json',{}),'scene':self.recording.name,'frames':self.record_frames,'pose_source':'Go2 simulation truth camera pose','semantic_ground_truth_used':False})
      # Optical camera coordinates: x right, y down, z forward. This is an
      # observed RGB-D preview, not a replacement for native HOV-SG semantics.
      self.preview_task=(self.preview_generation,self.preview_fusion,rgb.copy(),depth.copy(),np.asarray(state['truth_camera_pose']).copy());self.preview_wake.set()
     self.last_command=[v,vy,w];self.camera_hz=count/(time.monotonic()-started)
     atomic(STATE/'live-sensor.json',dict(truth_base_pose=state['truth_base_pose'],truth_camera_pose=state['truth_camera_pose'],wall_time=time.time(),sim_time=state['sim_time'],physics=state.get('physics'),pose_source='simulation ground truth',camera_hz=self.camera_hz))
    time.sleep(max(0.,1/12-(time.monotonic()-tick)))
  except Exception as e:
   with self.lock:self.zero();self.reason='sensor_error';self.error=str(e)
   import traceback;traceback.print_exc()
  finally:
   if stream:stream.close()
 def preview_worker(self):
  # Keep dense RGB-D fusion off the sensor/control loop. Only the newest pending
  # preview is kept; all original paired RGB-D frames remain on disk for HOV-SG.
  while True:
   self.preview_wake.wait();self.preview_wake.clear()
   with self.lock:task=self.preview_task;self.preview_task=None
   if task is None:continue
   generation,fusion,rgb,depth,pose=task
   try:
    h,wid=depth.shape;k=np.array([[wid/2,0,wid/2],[0,wid/2,h/2],[0,0,1.]])
    fusion.add(rgb,depth,pose,k);points=fusion.points.copy();colors=fusion.colors.astype(np.float32)/255.
    with self.lock:
     if generation==self.preview_generation and fusion is self.preview_fusion:self.preview_points=points;self.preview_colors=colors;self.preview_stamp+=1;self.preview_error=''
   except Exception as error:self.preview_error=str(error)
 def status(self):
  with self.lock:
   if time.monotonic()-self.inventory_time>5:
    self.inventory=maps(ROOT);self.datasets=[]
    for folder in sorted((ROOT/'data/val').iterdir()):
     if (folder/'rgb').is_dir():self.datasets.append(dict(scene=folder.name,frames=len(list((folder/'rgb').glob('*')))))
    self.inventory_time=time.monotonic()
   model=read(STATE/'model-status.json',{});pending=bool(list((STATE/'model-commands').glob('*.json')))
   if self.reason in ('building_graph','loading_map','cancelling_build') and not pending and model.get('state')=='ready':self.reason='map_ready'
   return dict(preview_budget=dict(limit=self.preview_fusion.limit,voxel_m=self.preview_fusion.voxel,budget_merges=self.preview_fusion.budget_merges),map_stream=self.point_tiles.stats,map_preview_error=self.preview_error,scene_choice=read(STATE/'scene-choice.json',{}),instance_label_scale_applied=self.instance_label_scale_applied,locomotion=dict(mode=self.state.get("locomotion_mode",locomotion_mode()),requested_mode=locomotion_mode(),actor=self.state.get("locomotion_actor",locomotion_mode()),flat_motion_assist=self.state.get("flat_motion_assist",False),max_forward_speed=self.state.get("max_forward_speed",.8),reverse_supported=True,lateral_supported=True,policy_depth_updates=self.state.get("policy_depth_updates",0),policy_depth_capture_ms=self.state.get("policy_depth_capture_ms",0)),world_view=self.update_robot.status(),world_view_error=self.world_view_error,task_pending=bool(list((STATE/'model-commands').glob('*.json'))),settings=self.settings,settings_defaults=DEFAULTS,settings_revision=self.settings_revision,saved_maps=self.inventory,datasets=self.datasets,current_capture=read(STATE/'current-capture.json',{}),active_map=read(STATE/'active-graph.json',{}),view_mode=self.view_mode,displayed_points=self.displayed_points,preview_points=len(self.preview_points),map_point_size=self.map_point_size,show_object_labels=self.show_object_labels,connected=time.monotonic()-self.updated<1,reason=self.reason,error=self.error,command=getattr(self,'last_command',[0,0,0]),camera_hz=round(getattr(self,'camera_hz',0),1),recording=self.recording is not None,record_frames=self.record_frames,following=self.following,base_pose=self.state.get('truth_base_pose'),model=read(STATE/'model-status.json',{}),graph=read(STATE/'graph-display.json',{}),query=read(STATE/'query-result.json',{}),plan=read(STATE/'planned-route.json',{}),pose_source='simulation ground truth',physical_scene=scene_id(),scene=scene_config()['label'],physics='原生 MuJoCo / Go2 关节策略')
 def visualize(self):
  while True:
   try:
    with self.lock:qpos=self.state.get('qpos')
    world=dict(self.settings['world'])
    if world!=self.world_settings_applied:
     try:self.update_robot.configure(world);self.world_settings_applied=world;self.world_view_error=''
     except Exception as error:self.world_view_error=str(error);raise
    if self.world_route is not None:self.world_route.visible=world['path'] and self.world_has_plan
    if self.world_target is not None:self.world_target.visible=world['path'] and self.world_has_plan
    if qpos is not None:
     if time.monotonic()-self.world_last_update>=1/world['refresh_hz']:
      self.update_robot(qpos);self.world_last_update=time.monotonic()
     pose=np.array(self.state['truth_base_pose']);yaw=math.atan2(pose[1,0],pose[0,0])
     quat=(math.cos(yaw/2),0,0,math.sin(yaw/2))
     if self.robot_pose_handle is None:
      self.robot_pose_handle=self.map.scene.add_frame('/robot-pose',position=pose[:3,3],wxyz=quat,axes_length=.3,axes_radius=.008)
      self.robot_label_handle=self.map.scene.add_label('/robot-location',text='Go2',position=pose[:3,3]+[0,0,.35])
     else:
      self.robot_pose_handle.position=pose[:3,3];self.robot_pose_handle.wxyz=quat;self.robot_label_handle.position=pose[:3,3]+[0,0,.35]
    cloud=STATE/'graph-cloud.npz'
    if cloud.exists() and cloud.stat().st_mtime!=self.cloud_stamp:
     with np.load(cloud) as d:self.cloud_data=(d['points'].copy(),d['colors'].copy())
     self.cloud_stamp=cloud.stat().st_mtime;self.applied_revision=-1
    if self.applied_revision!=self.settings_revision or (self.view_mode=='scan' and self.preview_stamp!=self.preview_applied and time.monotonic()-self.map_stream_last>=1/self.settings['display']['map_update_hz']):
     with self.lock:
      display=dict(self.settings['display']);revision=self.settings_revision;preview_stamp=self.preview_stamp
      points,colors=(self.preview_points,self.preview_colors) if self.view_mode=='scan' else (self.cloud_data if self.cloud_data is not None else (np.empty((0,3),np.float32),np.empty((0,3),np.float32)))
     self.displayed_points=self.point_tiles.update(points,colors,display);self.map_stream_last=time.monotonic()
     for label in self.object_labels:label.visible=self.show_object_labels and self.view_mode=='saved'
     for label in self.object_labels+self.candidate_labels:label.font_screen_scale=display['instance_label_scale']
     if self.map_target is not None:self.map_target.font_screen_scale=display['instance_label_scale']
     self.instance_label_scale_applied=display['instance_label_scale']
     for label in self.room_labels:label.visible=self.view_mode=='saved'
     if self.nav_handle is not None:self.nav_handle.visible=display['navigation'] and self.view_mode=='saved'
     self.applied_revision=revision;self.preview_applied=preview_stamp
    meta=STATE/'graph-display.json'
    if meta.exists() and meta.stat().st_mtime!=self.graph_stamp:
     d=read(meta,{})
     self.map.scene.reset();self.point_tiles.forget();self.robot_pose_handle=None;self.robot_label_handle=None;self.cloud_stamp=0.;self.cloud_handle=None;self.applied_revision=-1;self.view_mode='saved';self.object_labels=[];self.room_labels=[];self.candidate_labels=[];self.map_target=None;self.plan_stamp=0.;self.query_stamp=0.
     self.map.scene.set_background_image(np.full((2,2,3),[8,12,20],dtype=np.uint8))
     for room in d.get('rooms',[]):
      a,b=np.array(room['bounds']);position=(a+b)/2;position[2]=b[2]+.1
      self.room_labels.append(self.map.scene.add_label('/rooms/'+room['id'],text=room['name']+' · '+room['id'],position=position))
     for obj in d.get('objects',[]):
      label=self.map.scene.add_label('/objects/'+obj['id'],text=obj['name']+' · '+obj['id'],position=obj['center'],font_screen_scale=self.settings['display']['instance_label_scale']);label.visible=self.show_object_labels;self.object_labels.append(label)
     edges=np.array(d.get('nav_edges',[]),float)
     if len(edges):self.nav_handle=self.map.scene.add_line_segments('/native-navigation',points=edges,colors=(65,110,150),line_width=1.)
     self.graph_stamp=meta.stat().st_mtime;atomic(STATE/'view-mode.json',dict(mode='saved'))
    if self.labels_last!=self.show_object_labels:
     for label in self.object_labels:label.visible=self.show_object_labels and self.view_mode=='saved'
     self.labels_last=self.show_object_labels
    query=STATE/'query-result.json'
    if query.exists() and query.stat().st_mtime!=self.query_stamp:
     for label in self.candidate_labels:label.remove()
     self.candidate_labels=[]
     for candidate in read(query,{}).get('candidates',[]):
      self.candidate_labels.append(self.map.scene.add_label('/candidates/'+candidate['id'],text=candidate['name']+' · '+candidate['id'],position=candidate['center'],font_screen_scale=self.settings['display']['instance_label_scale']))
     self.query_stamp=query.stat().st_mtime
    plan=STATE/'planned-route.json'
    if plan.exists() and plan.stat().st_mtime!=self.plan_stamp:
     d=read(plan,{})
     if len(d.get('path',[]))<2:
      # Replacing a line/label with a frame removes its old Viser handle.
      self.world_has_plan=False;self.world_route=None;self.world_target=None;self.map_target=None
      for server in (self.map,self.world):
       server.scene.add_frame('/planned-route',show_axes=False).visible=False
       server.scene.add_frame('/target',show_axes=False).visible=False
      self.plan_stamp=plan.stat().st_mtime;continue
     self.world_has_plan=True
     p=np.array(d['path']);p[:,2]+=.08
     for server in (self.map,self.world):
      server.scene.add_frame('/planned-route',show_axes=False).visible=True
      if len(p)>1:route_handle=server.scene.add_line_segments('/planned-route',points=np.stack([p[:-1],p[1:]],axis=1),colors=(255,160,40),line_width=4.)
      target_handle=server.scene.add_label('/target',text=d['target_name']+' · '+d['target_id'],position=d['target_center'])
      if server is self.world:self.world_route=route_handle;self.world_target=target_handle
      else:self.map_target=target_handle;target_handle.font_screen_scale=self.settings['display']['instance_label_scale']
     self.plan_stamp=plan.stat().st_mtime
   except Exception:
    import traceback;traceback.print_exc()
   time.sleep(1/max(5,self.settings['world']['refresh_hz']))

class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def mjpeg(self):
  self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame');self.send_header('Cache-Control','no-store');self.end_headers()
  last=0.;deadline=time.monotonic()
  try:
   while True:
    with APP.lock:jpeg,stamp=APP.jpeg,APP.updated
    if not jpeg or stamp==last:time.sleep(.005);continue
    last=stamp;self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n');self.wfile.flush()
    deadline+=.1;now=time.monotonic()
    if deadline<now-.1:deadline=now
    time.sleep(max(0.,deadline-now))
  except (BrokenPipeError,ConnectionResetError,OSError):pass
 def send(self,data,kind='application/json',code=200):
  self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
 def do_GET(self):
  if self.path=='/' or self.path.startswith('/?'):self.send((WEB/'index.html').read_bytes(),'text/html; charset=utf-8')
  elif self.path=='/api/state':self.send(json.dumps(APP.status(),ensure_ascii=False).encode())
  elif self.path.startswith('/camera.mjpg'):self.mjpeg()
  elif self.path.startswith('/scene-options/'):
   import mimetypes
   from urllib.parse import unquote
   folder=(WEB/'scene-options').resolve();tail=unquote(self.path.split('?',1)[0][len('/scene-options/'):]) or 'index.html';path=(folder/tail).resolve()
   if path.is_relative_to(folder) and path.is_file():self.send(path.read_bytes(),mimetypes.guess_type(path)[0] or 'application/octet-stream')
   else:self.send(b'Not found','text/plain',404)
  elif self.path.startswith('/camera.jpg'):
   with APP.lock:jpeg=APP.jpeg
   self.send(jpeg,'image/jpeg') if jpeg else self.send(b'Camera is loading','text/plain',503)
  else:self.send(b'Not found','text/plain',404)
 def do_POST(self):
  try:
   if self.path!='/api/command':raise ValueError('Unknown endpoint')
   if 'application/json' not in self.headers.get('Content-Type',''):raise ValueError('JSON required')
   size=int(self.headers.get('Content-Length','0'))
   if not 0<size<8192:raise ValueError('Invalid request size')
   data=json.loads(self.rfile.read(size));APP.command(data);self.send(b'{"ok":true}')
  except Exception as e:self.send(json.dumps(dict(error=str(e)),ensure_ascii=False).encode(),code=400)
if __name__=='__main__':
 APP=Workbench();print('HOVSG_GO2_WORKBENCH_READY',flush=True);ThreadingHTTPServer(('0.0.0.0',18982),Handler).serve_forever()
