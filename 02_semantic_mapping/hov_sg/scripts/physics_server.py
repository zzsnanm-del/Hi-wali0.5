"""Reuse the existing bounded RPC/watchdog, substituting native MuJoCo integration."""
import sys,os
os.environ.setdefault('MUJOCO_GL','egl')
from types import ModuleType
from native_go2_physics import NativeGo2Physics
from pie_go2_physics import PieGo2Physics
module=ModuleType('go2_physics');module.Go2Physics=PieGo2Physics if any(a.endswith('.onnx') for a in sys.argv) else NativeGo2Physics
sys.modules['go2_physics']=module
import fast_physics_server as upstream
original_encode=upstream.encode_state
def encode_with_joints(state,layout):
 metadata,blobs=original_encode(state,layout)
 metadata['joint_qpos']=state['qpos']
 for key in ('locomotion_mode','locomotion_actor','flat_motion_assist','max_forward_speed','reverse_supported','lateral_supported','policy_depth_updates','policy_depth_capture_ms'):
  if key in state:metadata[key]=state[key]
 return metadata,blobs
upstream.encode_state=encode_with_joints
main=upstream.main
if __name__=='__main__':main()
