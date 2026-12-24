"""Native MuJoCo CPU integration with the unchanged deployed Go2 actor/conventions.

Only reset writes root qpos. Normal motion writes joint actuator targets and calls mj_step.
"""
import hashlib,inspect,json,time
from pathlib import Path
import mujoco
import numpy as np
import torch
from go2_policy import actuator_permutation,observation_torch,validate_command,control_profile

def matrix(position,rotation):
 t=np.eye(4);t[:3,:3]=np.asarray(rotation).reshape(3,3);t[:3,3]=position;return t

class NativeGo2Physics:
 validate_command=staticmethod(validate_command)
 def __init__(self,directory,policy,device='cpu'):
  self.directory=Path(directory);self.manifest=json.loads((self.directory/'manifest.json').read_text())
  self.model=mujoco.MjModel.from_xml_path(str(self.directory/'scene.xml'));self.data=mujoco.MjData(self.model)
  self.device='cpu';self.contact_period=.1;self.scene_xml_sha256=hashlib.sha256((self.directory/'scene.xml').read_bytes()).hexdigest()
  torch.set_num_threads(2)
  extra={'control_profile.json':''};self.policy=torch.jit.load(str(policy),map_location='cpu',_extra_files=extra).eval()
  self.profile=control_profile(policy,extra['control_profile.json']);self.policy_sha256=hashlib.sha256(Path(policy).read_bytes()).hexdigest()
  meta=self.manifest['robot']['robot_metadata'];self.home=torch.tensor(meta['default_joint_pos'],dtype=torch.float32)
  joints=[self.model.joint(n).id for n in meta['joint_names']]
  self.qadr=self.model.jnt_qposadr[joints];self.vadr=self.model.jnt_dofadr[joints]
  self.permutation=actuator_permutation(meta['joint_names'],meta['actuator_joints'])
  self.ids={mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,i):i for i in range(self.model.nbody)}
  self.base_id=self.ids['base_link'];root_joint=self.model.body_jntadr[self.base_id];self.root_qadr=self.model.jnt_qposadr[root_joint]
  self.gyro_adr=int(self.model.sensor('imu_ang_vel').adr[0]);self.floor=self.manifest['hovsg_scene_adapter']['floor_height']
  self.chassis_geom=self.model.geom('base1_collision').id
  self.base_camera=np.eye(4);self.base_camera[:3,:3]=self.manifest['robot']['camera_optical_rotation_base'];self.base_camera[:3,3]=self.manifest['robot']['camera_position_base']
  self.has_phase_threshold='phase_threshold' in inspect.signature(observation_torch).parameters
  self.calibration={};self.reset()
  errors=[]
  for item in self.manifest['articulated']:
   for binding in item['bindings']:
    i=self.ids[binding['body']];initial=matrix(self.data.xpos[i],self.data.xmat[i])
    self.calibration[binding['body']]=np.linalg.inv(initial)@np.asarray(binding['native_initial_map'])
    errors.append(np.linalg.norm(initial[:3,3]-np.asarray(binding['native_initial_joint_map'])[:3,3]))
  self.initial_link_origin_error_max_m=float(max(errors,default=0.))
 def reset(self):
  mujoco.mj_resetData(self.model,self.data);self.data.qpos[self.qadr]=self.home.numpy()
  self.last_action=torch.zeros(12);self.steps=0;self.policy_steps=0;self.sim_time=0.;self.remainder=0.
  mujoco.mj_forward(self.model,self.data)
 def status(self):
  return dict(ok=True,scene=self.manifest['scene'],device='cpu',physics='native MuJoCo CPU / deployed Go2 joint actor',physics_timestep=.005,physics_authority_count=1,actuated_motion=True,kinematic_root_motion=False,robot=self.manifest['robot'],base_to_camera=self.base_camera.tolist(),source_gs_used_for_camera=False,initial_link_origin_error_max_m=getattr(self,'initial_link_origin_error_max_m',0.),scene_xml_sha256=self.scene_xml_sha256,sim_time=self.sim_time,physics_steps=self.steps,policy_hz_sim=50.,policy_steps=self.policy_steps,policy_sha256=self.policy_sha256,policy_global_position_input=False)
 def state(self,force_contacts=False):
  mujoco.mj_kinematics(self.model,self.data)
  base=matrix(self.data.xpos[self.base_id],self.data.xmat[self.base_id])
  rigids={item['handle']:matrix(self.data.xpos[self.ids[item['body']]],self.data.xmat[self.ids[item['body']]]).tolist() for item in self.manifest['rigid']}
  links={}
  for item in self.manifest['articulated']:
   links[item['handle']]={str(b['link']):(matrix(self.data.xpos[self.ids[b['body']]],self.data.xmat[self.ids[b['body']]])@self.calibration.get(b['body'],np.eye(4))).tolist() for b in item['bindings']}
  collided=any(self.chassis_geom in c.geom for c in self.data.contact[:self.data.ncon])
  return {**self.status(),'truth_base_pose':base.tolist(),'truth_camera_pose':(base@self.base_camera).tolist(),'qpos':self.data.qpos.tolist(),'qvel':self.data.qvel.tolist(),'rigid_poses_map':rigids,'articulated_link_poses_map':links,'collided':bool(collided),'wheel_contact_count':0,'contact_diagnostic_age_s':0.,'capture_wall_monotonic':time.monotonic()}
 def step(self,request):
  dt=float(request.get('dt',.05));assert np.isfinite(dt) and 0<=dt<=.1
  command=validate_command(request.get('command',[0.]*5));started=time.perf_counter()
  exact=dt/.005+self.remainder;count=int(np.floor(exact+1e-9));self.remainder=exact-count
  with torch.inference_mode():
   for _ in range(count):
    if self.steps%4==0:
     extra={'phase_threshold':self.profile['phase_threshold']} if self.has_phase_threshold else {}
     obs=observation_torch(torch.tensor(self.data.sensordata[self.gyro_adr:self.gyro_adr+3],dtype=torch.float32),torch.tensor(self.data.qpos[self.root_qadr+3:self.root_qadr+7],dtype=torch.float32),torch.tensor(self.data.qpos[self.qadr],dtype=torch.float32),torch.tensor(self.data.qvel[self.vadr],dtype=torch.float32),command,self.policy_steps,self.last_action,self.home,**extra)
     self.last_action=self.policy(obs)[0];self.data.ctrl[:]=(self.home+.25*self.last_action).numpy()[self.permutation];self.policy_steps+=1
    mujoco.mj_step(self.model,self.data);self.steps+=1
  self.sim_time=self.steps*.005;s=self.state();base=np.array(s['truth_base_pose'])
  if base[2,3]<self.floor+.14 or base[2,2]<.5:raise RuntimeError('Go2 fall detected; no automatic root reset')
  s['physics_batch_ms']=(time.perf_counter()-started)*1000;return s
