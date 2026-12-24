"""Batch static MuJoCo display geometry; never used by the mapping model."""
from pathlib import Path
import math
from map_settings import DEFAULTS,validate
import numpy as np
import mujoco
import trimesh
from scipy.spatial.transform import Rotation

def geom_mesh(model,i):
 kind=model.geom_type[i];size=model.geom_size[i]
 if kind==mujoco.mjtGeom.mjGEOM_MESH:
  j=model.geom_dataid[i];va=model.mesh_vertadr[j];vn=model.mesh_vertnum[j];fa=model.mesh_faceadr[j];fn=model.mesh_facenum[j]
  return np.asarray(model.mesh_vert[va:va+vn]).copy(),np.asarray(model.mesh_face[fa:fa+fn]).copy()
 if kind==mujoco.mjtGeom.mjGEOM_BOX:mesh=trimesh.creation.box(extents=size*2)
 elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:mesh=trimesh.creation.icosphere(subdivisions=1,radius=size[0])
 elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:mesh=trimesh.creation.capsule(height=2*size[1],radius=size[0],count=[6,6])
 elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:mesh=trimesh.creation.cylinder(radius=size[0],height=2*size[1],sections=12)
 elif kind==mujoco.mjtGeom.mjGEOM_PLANE:mesh=trimesh.creation.box(extents=[50.,50.,.002])
 else:return None
 return np.array(mesh.vertices),np.array(mesh.faces)

def make_viewer(server,scene):
 model=mujoco.MjModel.from_xml_path(str(Path(scene)/'scene.xml'));data=mujoco.MjData(model);mujoco.mj_forward(model,data)
 robot=model.body('base_link').id;parts=[];faces=[];colors=[];offset=0;frames={}
 for i in range(model.ngeom):
  if model.geom_rgba[i,3]<.05:continue
  mesh=geom_mesh(model,i)
  if mesh is None:continue
  v,f=mesh;rgba=model.geom_rgba[i,:3];body=int(model.geom_bodyid[i])
  if model.body_rootid[body]==robot:
   if body not in frames:frames[body]=server.scene.add_frame('/robot/'+str(body),show_axes=False)
   quat=model.geom_quat[i];rot=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix();v=v@rot.T+model.geom_pos[i]
   server.scene.add_mesh_simple(f'/robot/{body}/geom{i}',vertices=v.astype(np.float32),faces=f.astype(np.uint32),color=tuple(int(c*255) for c in rgba))
  else:
   v=v@data.geom_xmat[i].reshape(3,3).T+data.geom_xpos[i]
   parts.append(v.astype(np.float32));faces.append((f+offset).astype(np.uint32));colors.append(np.tile((rgba*255).astype(np.uint8),(len(v),1)));offset+=len(v)
 return WorldViewer(server,model,data,robot,frames,np.concatenate(parts),np.concatenate(faces),np.concatenate(colors))

def display_mesh(vertices,faces,colors,settings):
 """Build a display-only cutaway from immutable arrays, preserving vertex color."""
 selected=faces
 v=vertices.copy()
 if settings['cutaway']:
  height=settings['cut_height'];selected=faces[np.min(vertices[faces,2],axis=1)<height-1e-6];v[:,2]=np.minimum(v[:,2],height)
 mesh=trimesh.Trimesh(vertices=v,faces=selected,vertex_colors=colors,process=False)
 mesh.remove_unreferenced_vertices()
 opacity=settings['opacity']
 mesh.visual.material=trimesh.visual.material.PBRMaterial(baseColorFactor=[255,255,255,round(opacity*255)],alphaMode='BLEND' if opacity<1 else 'OPAQUE',doubleSided=True,roughnessFactor=.85)
 return mesh

def camera_pose(settings,center,robot_position,robot_yaw):
 mode=settings['camera_mode'];target=np.array(robot_position if mode in ('robot','follow') else center,float).copy()
 if mode in ('robot','follow'):target[2]+=.15
 elevation=math.radians(89.5 if mode=='top' else settings['camera_elevation'])
 yaw=math.radians(settings['camera_yaw'])+(robot_yaw if mode=='follow' else 0.)
 offset=settings['camera_distance']*np.array([math.cos(elevation)*math.cos(yaw),math.cos(elevation)*math.sin(yaw),math.sin(elevation)])
 return target+offset,target

class WorldViewer:
 def __init__(self,server,model,data,robot,frames,vertices,faces,colors):
  self.server=server;self.model=model;self.data=data;self.robot=robot;self.frames=frames
  self.vertices=vertices;self.faces=faces;self.colors=colors;self.settings={};self.visible_faces=0
  # Percentile bounds ignore the large auxiliary floor plane and rare outliers.
  a,b=np.percentile(vertices[:,:2],[2,98],axis=0);self.center=np.r_[(a+b)/2,.5]
  self.robot_position=data.xpos[robot].copy();self.robot_yaw=0.;self.follow_pose=None;self.mesh_handle=None
  server.scene.set_up_direction('+z')
  self.grid=server.scene.add_grid('/world-grid',width=30,height=30,plane='xy',position=(float(self.center[0]),float(self.center[1]),.01),cell_size=.5,section_size=2.,cell_color=(65,85,105),section_color=(100,130,155),visible=False)
  self.marker=server.scene.add_label('/robot-location',text='Go2',position=self.robot_position+[0,0,.35])
 def configure(self,values):
  settings={**DEFAULTS['world'],**validate('world',values)};old=self.settings
  if not old or any(settings[k]!=old[k] for k in ('cutaway','cut_height','opacity')):
   mesh=display_mesh(self.vertices,self.faces,self.colors,settings)
   self.mesh_handle=self.server.scene.add_mesh_trimesh('/world',mesh);self.visible_faces=len(mesh.faces)
  self.grid.visible=settings['grid'];self.marker.visible=settings['robot_label'];self.settings=settings
  if not old or any(settings[k]!=old[k] for k in ('camera_mode','camera_distance','camera_yaw','camera_elevation','fov_deg')):self.reset_camera()
 def set_camera(self,client):
  if not self.settings:return
  position,target=camera_pose(self.settings,self.center,self.robot_position,self.robot_yaw)
  with client.atomic():
   client.camera.up_direction=(0.,0.,1.);client.camera.fov=math.radians(self.settings['fov_deg']);client.camera.position=position;client.camera.look_at=target
 def reset_camera(self):
  for client in self.server.get_clients().values():self.set_camera(client)
 def __call__(self,qpos):
  self.data.qpos[:]=qpos;mujoco.mj_kinematics(self.model,self.data)
  self.robot_position=self.data.xpos[self.robot].copy();rotation=self.data.xmat[self.robot].reshape(3,3);self.robot_yaw=math.atan2(rotation[1,0],rotation[0,0])
  self.marker.position=self.robot_position+[0,0,.35]
  for body,handle in self.frames.items():handle.position=self.data.xpos[body];handle.wxyz=self.data.xquat[body]
  if self.settings.get('camera_mode')=='follow':
   current=np.r_[self.robot_position,self.robot_yaw]
   if self.follow_pose is None or np.linalg.norm(current[:3]-self.follow_pose[:3])>.015 or abs(math.atan2(math.sin(current[3]-self.follow_pose[3]),math.cos(current[3]-self.follow_pose[3])))>.015:
    self.reset_camera();self.follow_pose=current
 def status(self):
  return dict(settings=self.settings,total_faces=len(self.faces),visible_faces=self.visible_faces,center=self.center.tolist(),robot_position=self.robot_position.tolist(),display_only=True)
