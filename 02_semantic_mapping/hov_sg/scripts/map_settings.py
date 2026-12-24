"""Validated UI settings. Mapping values map directly to original Hydra fields."""
import json,math,time
from pathlib import Path
DEFAULTS={
 'display':dict(map_update_hz=1.,point_size=.016,max_points=600000,min_height=-.1,max_height=2.7,point_shape='circle',instance_label_scale=1.,labels=False,navigation=True),
 'world':dict(camera_mode='overview',camera_distance=18.,camera_yaw=-65.,camera_elevation=50.,fov_deg=55.,cutaway=True,cut_height=2.,opacity=1.,grid=False,robot_label=True,path=True,refresh_hz=10),
 'mapping':dict(voxel_size=.02,skip_frames=10,grid_resolution=.05,points_per_side=12,pred_iou_thresh=.88,stability_score_thresh=.95),
}
LIMITS={
 'display':dict(map_update_hz=(.5,5),point_size=(.004,.12),instance_label_scale=(.25,1.5),max_points=(20000,1000000),min_height=(-1,4),max_height=(-.9,5)),
 'world':dict(camera_distance=(2,35),camera_yaw=(-180,180),camera_elevation=(10,85),fov_deg=(30,90),cut_height=(.5,4),opacity=(.15,1),refresh_hz=(2,15)),
 'mapping':dict(voxel_size=(.01,.08),skip_frames=(1,30),grid_resolution=(.03,.15),points_per_side=(8,24),pred_iou_thresh=(.7,.99),stability_score_thresh=(.8,.99)),
}
INTEGER={'max_points','skip_frames','points_per_side','refresh_hz'}
def atomic(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_name(path.name+'.'+str(time.time_ns())+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False));temp.replace(path)
def validate(group,values):
 if group not in DEFAULTS or not isinstance(values,dict):raise ValueError('无效参数组')
 if set(values)-set(DEFAULTS[group]):raise ValueError('未知参数')
 result={}
 for key,value in values.items():
  if key in LIMITS[group]:
   lo,hi=LIMITS[group][key]
   if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo<=value<=hi:raise ValueError(f'{key} 应在 {lo}–{hi} 之间')
   if key in INTEGER and value!=int(value):raise ValueError(f'{key} 必须是整数')
   result[key]=int(value) if key in INTEGER else float(value)
  elif key=='camera_mode':
   if value not in ('overview','top','robot','follow'):raise ValueError('无效仿真视角')
   result[key]=value
  elif key=='point_shape':
   if value not in ('circle','square'):raise ValueError('无效点形状')
   result[key]=value
  else:
   if not isinstance(value,bool):raise ValueError('显示开关必须为布尔值')
   result[key]=value
 return result
def load(path):
 result={group:dict(v) for group,v in DEFAULTS.items()}
 try:
  data=json.loads(Path(path).read_text())
  for group in result:result[group].update(validate(group,data.get(group,{})))
  if result['display']['min_height']>=result['display']['max_height']:raise ValueError('高度范围无效')
 except (OSError,ValueError,TypeError):return {g:dict(v) for g,v in DEFAULTS.items()}
 return result
def maps(root):
 result=[]
 for nav in (Path(root)/'maps').glob('**/graph/nav_graph/global_nav_graph_graph.json'):
  directory=nav.parents[2]
  if 'builds' in directory.relative_to(root/'maps').parts:continue
  try:meta=json.loads((directory/'map-info.json').read_text())
  except (OSError,ValueError):meta={}
  basename=directory.name;tail=basename.rsplit('-',1)[-1];scene=basename.rsplit('-',1)[0] if tail.isdigit() and len(tail)>=17 else basename
  result.append(dict(id=str(directory.relative_to(root/'maps')),name=meta.get('name',directory.name),scene=meta.get('scene',scene),created=meta.get('created',nav.stat().st_mtime),settings=meta.get('settings'),kind='semantic',physical_scene=meta.get('physical_scene','hssd-105515301-173104305'),path=str(directory)))
 for info in (Path(root)/'maps/drafts').glob('*/map-info.json'):
  try:
   meta=json.loads(info.read_text());directory=info.parent
   result.append(dict(id=str(directory.relative_to(root/'maps')),name=meta['name'],scene=meta['scene'],created=meta['created'],kind='draft',physical_scene=meta.get('physical_scene'),path=str(directory)))
  except (OSError,ValueError,KeyError):continue
 return sorted(result,key=lambda m:m['created'],reverse=True)
def resolve_map(root,identifier):
 path=(root/'maps'/str(identifier)).resolve()
 if not path.is_relative_to((root/'maps').resolve()) or not (path/'graph/nav_graph/global_nav_graph_graph.json').is_file():raise ValueError('地图不存在或尚未完成构建')
 return path
