"""Run native HOV-SG build/query code; export results for a separate browser viewer."""
import gc,json,os,subprocess,time,traceback,re,signal,shutil
from map_settings import DEFAULTS,validate,resolve_map
from pathlib import Path
import networkx as nx
import numpy as np
import open3d as o3d
from omegaconf import OmegaConf
from scipy.spatial import cKDTree
import torch
from hovsg.graph.graph import Graph
from language_adapter import available,parse_instruction
from scene_config import scene_id
ROOT=Path('/task');os.chdir(ROOT/'src/HOV-SG');STATE=ROOT/'state';COMMANDS=STATE/'model-commands';COMMANDS.mkdir(exist_ok=True)
ROOM_TYPES=['office','kitchen','bathroom','bedroom','living room','dining room','corridor','garage','closet','meeting room']
MAP_TO_HAB=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]],float)

def atomic(path,data):
 path=Path(path);tmp=path.with_name(path.name+'.'+str(time.time_ns())+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False));tmp.replace(path)
def to_map(points):return np.asarray(points)@MAP_TO_HAB[:3,:3]

class Service:
 def __init__(self):
  self.graph=None;self.directory=None;self.native_nav=None;self.status={'state':'waiting_for_graph','floors':0,'rooms':0,'objects':0,'error':''}
  try:
   previous=json.loads((STATE/'model-status.json').read_text())
   for key in ('last_build','stage','progress','build_log','mapping_settings'):
    if key in previous:self.status[key]=previous[key]
  except (OSError,ValueError):pass
  self.publish()
 def publish(self):atomic(STATE/'model-status.json',{**self.status,'job_schema':2,'updated':time.time(),'upstream_commit':'d6e65a53c8be6faec3f01f00d1644d967f89e605','free_text_enabled':available()})
 def load(self,directory):
  directory=Path(directory).resolve();assert directory.is_relative_to(ROOT/'maps')
  info_file=directory/'map-info.json'
  info=json.loads(info_file.read_text()) if info_file.exists() else {}
  if info.get('physical_scene','hssd-105515301-173104305')!=scene_id():raise ValueError('地图与当前物理场景不一致')
  atomic(STATE/'planned-route.json',dict(path=[]));atomic(STATE/'query-result.json',dict(candidates=[]))
  self.status.update(state='loading_graph',error='');self.publish()
  cfg=OmegaConf.create(dict(main=dict(device='cuda',graph_path=str(directory/'graph'),long_query=dict(spec=['obj','room'])),models=dict(clip=dict(type='ViT-H-14',checkpoint='/task/checkpoints/laion2b_s32b_b79k.bin'))))
  self.graph=Graph(cfg);self.graph.load_graph(str(directory/'graph'))
  self.graph.generate_room_names(generate_method='view_embedding',default_room_types=ROOM_TYPES)
  self.graph.save_graph(str(directory/'graph'));self.directory=directory
  self.native_nav=nx.node_link_graph(json.loads((directory/'graph/nav_graph/global_nav_graph_graph.json').read_text()))
  self.export();atomic(STATE/'active-graph.json',dict(path=str(directory)))
  try:info=json.loads((directory/'map-info.json').read_text())
  except (OSError,ValueError):info={}
  self.status['active_mapping_settings']=info.get('settings')
  self.status.update(state='ready',floors=len(self.graph.floors),rooms=len(self.graph.rooms),objects=len(self.graph.objects),nav_nodes=self.native_nav.number_of_nodes(),nav_edges=self.native_nav.number_of_edges(),graph_path=str(directory),error='');self.publish()
 def export(self):
  g=self.graph
  records=[]
  for obj in g.objects:
   p=to_map(np.asarray(obj.pcd.points));box=[p.min(axis=0).tolist(),p.max(axis=0).tolist()]
   records.append(dict(id=obj.object_id,name=obj.name,room_id=obj.room_id,bounds=box,center=p.mean(axis=0).tolist()))
  rooms=[dict(id=r.room_id,name=r.name,floor_id=r.floor_id,objects=[o.object_id for o in r.objects],bounds=[to_map(np.asarray(r.pcd.points)).min(axis=0).tolist(),to_map(np.asarray(r.pcd.points)).max(axis=0).tolist()]) for r in g.rooms]
  floors=[dict(id=f.floor_id,name=f.name,rooms=[r.room_id for r in f.rooms]) for f in g.floors]
  edges=[]
  for a,b in self.native_nav.edges:
   edges.append(to_map(np.array([self.native_nav.nodes[a]['pos'],self.native_nav.nodes[b]['pos']])).tolist())
  atomic(STATE/'graph-display.json',dict(floors=floors,rooms=rooms,objects=records,nav_edges=edges,directory=str(self.directory),graph_nodes=g.graph.number_of_nodes(),graph_edges=g.graph.number_of_edges(),source='native HOV-SG predicted hierarchy; no HSSD labels',coordinate_frame='metric Z-up map'))
  cloud=o3d.io.read_point_cloud(str(self.directory/'full_pcd.ply'));p=np.asarray(cloud.points);c=np.asarray(cloud.colors)
  tmp=STATE/'graph-cloud.tmp.npz'
  np.savez_compressed(tmp,points=to_map(p).astype(np.float32),colors=c.astype(np.float32));tmp.replace(STATE/'graph-cloud.npz')
  self.obstacles=to_map(p)
  info_path=self.directory/'map-info.json';info=json.loads(info_path.read_text()) if info_path.exists() else {}
  self.navigation_profile=info.get('navigation_profile',{})
  floor=float(self.navigation_profile.get('floor_zero_level',np.percentile(self.obstacles[:,2],1)))
  minimum=float(self.navigation_profile.get('obstacle_min_height',.12));maximum=float(self.navigation_profile.get('obstacle_max_height',.7))
  obstacles=self.obstacles[(self.obstacles[:,2]>floor+minimum)&(self.obstacles[:,2]<floor+maximum)]
  self.obstacle_tree=cKDTree(obstacles[:,:2]) if len(obstacles) else None
 def build(self,scene,settings=None,name=''):
  if not scene or not all(c.isalnum() or c in '_-' for c in scene):raise ValueError('无效数据集名称')
  settings={**DEFAULTS['mapping'],**validate('mapping',settings or {})}
  dataset=ROOT/'data/val'/scene
  frames=sorted((dataset/'rgb').glob('*.jpg'))+sorted((dataset/'rgb').glob('*.png'))
  if len(frames)<max(10,settings['skip_frames']*2+1):raise ValueError('当前采集帧不足；请继续移动采集，或降低跳帧间隔，至少保留 3 个处理视角')
  for frame in frames:
   if not (dataset/'depth'/(frame.stem+'.png')).exists() or not (dataset/'pose'/(frame.stem+'.txt')).exists():raise ValueError('RGB / 深度 / 位姿配对不完整')
  previous=self.directory
  job=str(time.time_ns());staging=ROOT/'maps/builds'/job;staging.mkdir(parents=True)
  request=staging/'mapping-settings.json';atomic(request,settings)
  launcher=staging/'build-graph.sh';shutil.copyfile(ROOT/'scripts/build_graph.sh',launcher)
  log=ROOT/'logs'/('build-'+scene+'-'+job+'.log')
  atomic(STATE/'planned-route.json',dict(path=[]));atomic(STATE/'query-result.json',dict(candidates=[]))
  self.graph=None;gc.collect();torch.cuda.empty_cache()
  cancel=STATE/'cancel-build';cancel.unlink(missing_ok=True)
  self.status.update(state='building_graph',error='',dataset_scene=scene,build_id=job,build_started=time.time(),build_log=str(log),stage='starting',progress=None,log_tail='',mapping_settings=settings);self.publish()
  process=None
  try:
   with log.open('w') as f:
    process=subprocess.Popen(['bash',str(launcher),scene,str(staging),str(request)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    while process.poll() is None:
     if cancel.exists():
      os.killpg(process.pid,signal.SIGTERM)
      try:process.wait(timeout=10)
      except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
      raise ValueError('已取消本次构建，保留之前的地图和 RGB-D 数据')
     text=log.read_text(errors='replace')[-12000:]
     if (staging/'hm3dsem'/scene/'full_pcd.ply').exists():stage='hierarchy_and_navigation'
     elif 'Merging 3d masks' in text:stage='merging_instances'
     elif 'Extracting features' in text:stage='extracting_features'
     else:stage=self.status.get('stage','starting')
     percentages=re.findall(r'(\d+)%\|',text)
     self.status.update(log_tail=text[-1800:],stage=stage,progress=int(percentages[-1]) if percentages and stage in ('extracting_features','merging_instances') else None);self.publish();time.sleep(2)
    if process.returncode:raise RuntimeError('原作建图失败；旧地图已保留。请查看日志：'+str(log))
   completed=staging/'hm3dsem'/scene
   if not (completed/'graph/nav_graph/global_nav_graph_graph.json').exists():raise RuntimeError('原作未生成完整导航图；旧地图已保留')
   destination=ROOT/'maps/library'/(scene+'-'+job);destination.parent.mkdir(exist_ok=True);completed.rename(destination)
   atomic(destination/'map-info.json',dict(name=name or scene,scene=scene,created=time.time(),settings=settings,source_frames=len(frames),build_id=job,physical_scene=scene_id()))
   self.load(destination)
   self.status.update(stage='complete',progress=100,last_build=dict(id=job,scene=scene,path=str(destination),success=True));self.publish()
  except Exception as error:
   if previous and (previous/'graph/nav_graph/global_nav_graph_graph.json').exists():self.load(previous)
   self.status.update(stage='cancelled' if cancel.exists() else 'failed',progress=None,last_build=dict(id=job,scene=scene,success=False,error=str(error)));self.publish()
   raise
  finally:cancel.unlink(missing_ok=True)
 def query(self,command):
  atomic(STATE/'query-result.json',dict(candidates=[]))
  atomic(STATE/'planned-route.json',dict(path=[]))
  if self.graph is None:raise ValueError('语义图尚未构建完成')
  text=str(command.get('object','')).strip();room=str(command.get('room','')).strip()
  if not text or len(text)>500 or len(room)>200:raise ValueError('请输入目标对象描述')
  g=self.graph;self.status.update(state='querying',error='');self.publish()
  instruction=text
  if command.get('language'):
   room,text=parse_instruction(instruction)
  room_ids=g.query_room(room) if room else []
  ids,room_ids=g.query_object(text,room_ids=room_ids,top_k=min(5,len(g.objects)),negative_prompt=['background'])
  objects=[g.objects[i] for i in ids];rooms=[g.rooms[i] for i in room_ids]
  rows=[]
  for obj,r in zip(objects,rooms):
   p=to_map(np.asarray(obj.pcd.points));rows.append(dict(id=obj.object_id,name=obj.name,room_id=r.room_id,room_name=r.name,center=p.mean(axis=0).tolist(),bounds=[p.min(axis=0).tolist(),p.max(axis=0).tolist()]))
  atomic(STATE/'query-result.json',dict(text=text,room=room,instruction=instruction,candidates=rows,method='native HOV-SG CLIP room/object matching',wall_time=time.time(),language_parser='disabled' if command.get('language') else 'explicit room/object fields; no LLM used'))
  self.status.update(state='ready',error='');self.publish()
 def plan(self,object_id):
  atomic(STATE/'planned-route.json',dict(path=[]))
  if self.graph is None:raise ValueError('语义图尚未就绪')
  live=json.loads((STATE/'live-sensor.json').read_text())
  if time.time()-live['wall_time']>3:raise ValueError('机器人位姿已过期')
  base=np.array(live['truth_base_pose']);start=base[:2,3]
  obj=next((o for o in self.graph.objects if o.object_id==object_id),None)
  if obj is None:raise ValueError('目标对象不存在')
  p=to_map(np.asarray(obj.pcd.points));center=p.mean(axis=0);nav=self.native_nav.copy()
  positions={n:to_map(np.array([nav.nodes[n]['pos']]))[0] for n in nav.nodes}
  # Native topology is retained; remove routes that cannot fit a Go2 body or change level.
  for a,b in list(nav.edges):
   pa,pb=positions[a],positions[b]
   count=max(2,int(np.ceil(np.linalg.norm(pb[:2]-pa[:2])/.08)))
   samples=np.linspace(pa[:2],pb[:2],count)
   if abs(pa[2]-pb[2])>.08 or (self.obstacle_tree is not None and self.obstacle_tree.query(samples)[0].min()<.26):nav.remove_edge(a,b)
  ground=base[2,3]-.30
  available=[n for n in nav if nav.degree(n)>0 and abs(positions[n][2]-ground)<.25]
  if not available:raise ValueError('原生导航图暂无适合 Go2 的单层通路')
  source=None
  for node in sorted(available,key=lambda n:np.linalg.norm(positions[n][:2]-start)):
   distance=np.linalg.norm(positions[node][:2]-start)
   if distance>.9:break
   samples=np.linspace(start,positions[node][:2],max(2,int(np.ceil(distance/.08))))
   if self.obstacle_tree is None or self.obstacle_tree.query(samples)[0].min()>=.26:source=node;break
  if source is None:raise ValueError('当前位置无法安全接入已观测原生导航图，请先采集当前位置的 RGB-D')
  reachable=nx.node_connected_component(nav,source)
  candidates=sorted(reachable,key=lambda n:np.linalg.norm(positions[n][:2]-center[:2]))
  camera=np.array(live['truth_camera_pose'])
  # The stopping pose must leave room for the forward camera and its depth guard.
  standoff=.55+float(np.linalg.norm(camera[:2,3]-base[:2,3]))+.05
  target_tree=cKDTree(p[:,:2])
  target=next((n for n in candidates if target_tree.query(positions[n][:2])[0]>=standoff),None)
  if target is None or np.linalg.norm(positions[target][:2]-center[:2])>2.5:raise ValueError('原生图中找不到满足相机安全距离的目标停靠点')
  route=nx.shortest_path(nav,source,target,weight=lambda a,b,d:float(np.linalg.norm(positions[a]-positions[b])))
  points=np.array([np.r_[start,positions[source][2]],*[positions[n] for n in route]])
  atomic(STATE/'planned-route.json',dict(id=str(time.time_ns()),path=points.tolist(),target_id=obj.object_id,target_name=obj.name,target_center=center.tolist(),target_standoff_m=standoff,surface_clearance_at_goal_m=float(target_tree.query(positions[target][:2])[0]),target_bounds=[p.min(axis=0).tolist(),p.max(axis=0).tolist()],frame='map',planner='shortest path on native HOV-SG Voronoi edges; Go2 clearance filter',pose_source='simulation ground truth',wall_time=time.time()))
 def loop(self):
  active=STATE/'active-graph.json'
  if active.exists():
   try:self.load(json.loads(active.read_text())['path'])
   except Exception as e:self.status.update(state='error',error=str(e));self.publish();traceback.print_exc()
  for interrupted in COMMANDS.glob('*.processing'):
   interrupted.rename(interrupted.with_suffix('.interrupted'))
  heartbeat=0.
  while True:
   if time.monotonic()-heartbeat>5:self.publish();heartbeat=time.monotonic()
   files=sorted(COMMANDS.glob('*.json'))
   for file in files:
    try:
     command=json.loads(file.read_text());file.rename(file.with_suffix('.processing'))
     kind=command.get('type')
     if kind=='build':self.build(command['scene'],command.get('settings'),command.get('name',''))
     elif kind=='load':
      old=self.directory
      try:self.load(resolve_map(ROOT,command['map_id']))
      except Exception:
       if old:self.load(old)
       raise
     elif kind=='query':self.query(command)
     elif kind=='plan':self.plan(command['object_id'])
     else:raise ValueError('未知模型命令')
     self.status.update(state='ready' if self.graph else 'waiting_for_graph',error='');self.publish()
    except Exception as e:
     traceback.print_exc();self.status.update(state='ready' if self.graph else 'error',error=str(e));self.publish()
    finally:
     done=file.with_suffix('.processing')
     if done.exists():done.rename(file.with_suffix('.done'))
   time.sleep(.25)
if __name__=='__main__':Service().loop()
