"""Unchanged CAD pose synchronization; expose joint qpos for the independent viewer."""
import cad_physics_server as upstream
from scene_config import scene_config
_make_sim=upstream.make_sim
def make_private_sim(*args,**kwargs):
 sim=_make_sim(*args,**kwargs);manager=sim.get_rigid_object_manager();available=set(manager.get_object_handles())
 for handle in scene_config().get('removed_rigid_handles',[]):
  if handle not in available:raise ValueError('Private obstacle handle missing: '+handle)
  manager.remove_object_by_handle(handle)
 return sim
upstream.make_sim=make_private_sim
class HSSDRenderer(upstream.CADPhysicsRenderer):
 def status(self):
  return {**super().status(),'observation_representation':scene_config()['label']+' / native MuJoCo Go2 pose synchronization'}
 def step(self,request):
  state,blobs=super().step(request);state['qpos']=self.last['joint_qpos']
  for key in ('locomotion_mode','locomotion_actor','flat_motion_assist','max_forward_speed','reverse_supported','lateral_supported','policy_depth_updates','policy_depth_capture_ms'):
   if key in self.last:state[key]=self.last[key]
  return state,blobs
upstream.CADPhysicsRenderer=HSSDRenderer
if __name__=='__main__':upstream.main()
