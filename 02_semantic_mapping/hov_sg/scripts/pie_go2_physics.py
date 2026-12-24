"""Private native-MuJoCo integration of copied PIE deployment and legacy flat mode.

Only reset writes free-root qpos. Normal motion applies joint targets and mj_step.
The mapping camera retains its original calibration; PIE has a separate depth camera.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import hashlib,inspect,json,math,sys,time
from pathlib import Path
import mujoco,numpy as np,torch
from native_go2_physics import NativeGo2Physics,matrix
from go2_policy import observation_torch,control_profile
ROOT=Path('/task');sys.path.insert(0,str(ROOT/'vendor/parkour_pie'))
from deploy.pie.sim2sim.contract import ACTUATED_JOINT_NAMES,DEFAULT_JOINT_POS,ACTION_SCALE,JOINT_STIFFNESS,JOINT_DAMPING,JOINT_ARMATURE,JOINT_EFFORT_LIMIT,ProprioHistory,DepthHistory,build_proprioception,preprocess_depth_z
from deploy.pie.sim2sim.policy_runtime import PieOnnxPolicy
from deploy.pie.sim2sim.go2_pie_sim2sim import DepthCamera
MODE_FILE=ROOT/'state/locomotion-mode.json'
def configured_mode():
 try:value=json.loads(MODE_FILE.read_text()).get('mode','pie')
 except (OSError,ValueError):value='pie'
 return value if value in ('pie','legacy') else 'pie'

class PieGo2Physics(NativeGo2Physics):
 @staticmethod
 def validate_command(command):
  c=np.asarray(command,float)
  if c.shape!=(5,) or not np.isfinite(c).all() or np.linalg.norm(c[[2,4]])>1e-6:raise ValueError('Go2 accepts vx, vy, yaw; no root height/pitch commands')
  mode=configured_mode();omni=abs(c[1])>1e-6 or c[0]<0
  return np.array([np.clip(c[0],-.2,.35 if omni or mode=='legacy' else .8),np.clip(c[1],-.2,.2),np.clip(c[3],-.6,.6)],float)
 def __init__(self,directory,policy,device='cpu'):
  self.directory=Path(directory);self.manifest=json.loads((self.directory/'manifest.json').read_text());self.model=mujoco.MjModel.from_xml_path(str(self.directory/'scene.xml'));self.data=mujoco.MjData(self.model);self.device='cpu';self.contact_period=.1
  self.scene_xml_sha256=hashlib.sha256((self.directory/'scene.xml').read_bytes()).hexdigest();self.policy_sha256=hashlib.sha256(Path(policy).read_bytes()).hexdigest();self.policy=PieOnnxPolicy(Path(policy),provider='cpu');torch.set_num_threads(2)
  extra={'control_profile.json':''};self.legacy=torch.jit.load(str(ROOT/'checkpoints/go2-policy/policy.ts'),map_location='cpu',_extra_files=extra).eval();self.profile=control_profile(ROOT/'checkpoints/go2-policy/policy.ts',extra['control_profile.json']);self.has_phase_threshold='phase_threshold' in inspect.signature(observation_torch).parameters
  joints=[self.model.joint(n).id for n in ACTUATED_JOINT_NAMES];self.qadr=self.model.jnt_qposadr[joints];self.vadr=self.model.jnt_dofadr[joints];self.actuator_ids=np.array([next(i for i in range(self.model.nu) if self.model.actuator_trnid[i,0]==j) for j in joints]);self.home=DEFAULT_JOINT_POS.copy()
  self.ids={mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,i):i for i in range(self.model.nbody)};self.base_id=self.ids['base_link'];self.root_qadr=int(self.model.jnt_qposadr[self.model.body_jntadr[self.base_id]]);self.gyro_adr=int(self.model.sensor('imu_ang_vel').adr[0]);self.floor=self.manifest['hovsg_scene_adapter']['floor_height'];self.chassis_geom=self.model.geom('base1_collision').id
  self.base_camera=np.eye(4);self.base_camera[:3,:3]=self.manifest['robot']['camera_optical_rotation_base'];self.base_camera[:3,3]=self.manifest['robot']['camera_position_base'];self.mode='';self.calibration={};self.proprio_history=ProprioHistory();self.depth_history=DepthHistory();self.depth_capture_count=0;self.depth_capture_ms=0.;self.depth_camera=None;self.reset()
  errors=[]
  for item in self.manifest['articulated']:
   for binding in item['bindings']:
    i=self.ids[binding['body']];initial=matrix(self.data.xpos[i],self.data.xmat[i]);self.calibration[binding['body']]=np.linalg.inv(initial)@np.asarray(binding['native_initial_map']);errors.append(np.linalg.norm(initial[:3,3]-np.asarray(binding['native_initial_joint_map'])[:3,3]))
  self.initial_link_origin_error_max_m=float(max(errors,default=0))
 def reset(self):
  mujoco.mj_resetData(self.model,self.data);self.data.qpos[self.qadr]=self.home;self.last_action=np.zeros(12,np.float32);self.steps=0;self.policy_steps=0;self.sim_time=0.;self.remainder=0.;self.policy.reset();self.proprio_history.reset();self.depth_history.reset();self.mode='';self.actor_mode='';self.mode_steps=0;self.data.ctrl[self.actuator_ids]=self.home;mujoco.mj_forward(self.model,self.data);self._set_mode(configured_mode())
 def _set_mode(self,mode):
  if mode==self.mode:return
  self.mode=mode;self._set_actor(mode)
 def _set_actor(self,mode):
  if mode==self.actor_mode:return
  if mode=='pie':
   for i,a in enumerate(self.actuator_ids):
    self.model.actuator_gainprm[a,0]=JOINT_STIFFNESS[i];self.model.actuator_biasprm[a,1]=-JOINT_STIFFNESS[i];self.model.actuator_biasprm[a,2]=-JOINT_DAMPING[i];self.model.actuator_forcerange[a]=[-JOINT_EFFORT_LIMIT[i],JOINT_EFFORT_LIMIT[i]];self.model.dof_armature[self.vadr[i]]=JOINT_ARMATURE[i]
  else:
   for i,(a,v) in enumerate(zip(self.actuator_ids,self.manifest['legacy_actuators'])):
    self.model.actuator_gainprm[a]=v['gain'];self.model.actuator_biasprm[a]=v['bias'];self.model.actuator_forcerange[a]=v['force_range'];self.model.dof_armature[self.vadr[i]]=v['armature']
  self.actor_mode=mode;self.mode_steps=0;self.policy.reset();self.proprio_history.reset();self.depth_history.reset()
 def status(self):
  return {**super().status(),'physics':'native MuJoCo CPU / PIE depth-history actor + legacy flat mode','locomotion_mode':self.mode,'locomotion_actor':self.actor_mode,'flat_motion_assist':self.mode=='pie' and self.actor_mode=='legacy','max_forward_speed':.8 if self.mode=='pie' else .35,'reverse_supported':True,'lateral_supported':True,'policy_depth_camera_separate':True,'policy_depth_updates':self.depth_capture_count,'policy_depth_capture_ms':self.depth_capture_ms,'policy_providers':self.policy.providers,'kinematic_root_motion':False}
 def step(self,request):
  dt=float(request.get('dt',.05))
  if not np.isfinite(dt) or not 0<=dt<=.1:raise ValueError('Invalid physics dt')
  self._set_mode(configured_mode());command=self.validate_command(request.get('command',[0.]*5));started=time.perf_counter();exact=dt/.005+self.remainder;count=int(np.floor(exact+1e-9));self.remainder=exact-count
  # This snapshot tracks forward speed well, but low-speed / zero-vx yaw poorly. Use
  # the retained actor only for slow motion and stationary turns near the authored flat floor.
  flat=float(self.data.xmat[self.base_id,8])>.97 and .22<float(self.data.xpos[self.base_id,2])-self.floor<.40
  assist=self.mode=='pie' and (abs(command[1])>1e-6 or command[0]<0 or (flat and ((0<command[0]<.20) or (abs(command[0])<1e-6 and abs(command[2])>.02))))
  self._set_actor('legacy' if assist else self.mode)
  with torch.inference_mode():
   for _ in range(count):
    if self.steps%4==0:
     gyro=self.data.sensordata[self.gyro_adr:self.gyro_adr+3].astype(np.float32);quat=self.data.qpos[self.root_qadr+3:self.root_qadr+7].astype(np.float32);q=self.data.qpos[self.qadr].astype(np.float32);v=self.data.qvel[self.vadr].astype(np.float32)
     if self.actor_mode=='pie':
      if self.mode_steps%5==0:
       # EGL contexts must be created in the PhysicsClock worker that uses them.
       if self.depth_camera is None:self.depth_camera=DepthCamera(self.model,self.model.camera('front_depth').id)
       capture_started=time.perf_counter();raw=self.depth_camera.capture(self.data);self.depth_capture_ms=(time.perf_counter()-capture_started)*1000;self.depth_history.append(preprocess_depth_z(raw));self.depth_capture_count+=1
      obs=build_proprioception(gyro,quat,command,q,v,self.last_action);self.proprio_history.append(obs);action=self.policy(obs,self.proprio_history.array,self.depth_history.array)
     else:
      extra={'phase_threshold':self.profile['phase_threshold']} if self.has_phase_threshold else {};obs=observation_torch(torch.from_numpy(gyro),torch.from_numpy(quat),torch.from_numpy(q),torch.from_numpy(v),command,self.mode_steps,torch.from_numpy(self.last_action),torch.from_numpy(self.home),**extra);action=self.legacy(obs)[0].numpy()
     if not np.isfinite(action).all():raise RuntimeError('Nonfinite policy output')
     self.last_action=np.asarray(action,np.float32);self.data.ctrl[self.actuator_ids]=self.home+ACTION_SCALE*self.last_action;self.policy_steps+=1;self.mode_steps+=1
    mujoco.mj_step(self.model,self.data);self.steps+=1
  self.sim_time=self.steps*.005;s=self.state();base=np.array(s['truth_base_pose'])
  if not np.isfinite(self.data.qpos).all() or base[2,3]<self.floor+.14 or base[2,2]<.5:raise RuntimeError('Go2 fall detected; no automatic root reset')
  s['physics_batch_ms']=(time.perf_counter()-started)*1000;return s
