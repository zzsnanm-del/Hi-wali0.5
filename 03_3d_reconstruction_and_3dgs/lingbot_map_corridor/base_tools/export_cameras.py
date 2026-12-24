"""Export explicitly named camera transforms without rewriting raw predictions."""
from pathlib import Path
import json
import numpy as np

r=Path('/output')
m=json.loads((r/'run_manifest.json').read_text())
if m.get('saved_extrinsic_convention')!='w2c':
    raise RuntimeError('This export expects the convention verified for 706_2')
world_to_camera=[];camera_to_world=[];intrinsics=[]
for p in sorted((r/'predictions').glob('frame_*.npz')):
    with np.load(p) as f:
        E=f['extrinsic'];T=np.eye(4,dtype=np.float32);T[:3]=E
        C=np.eye(4,dtype=np.float32);C[:3,:3]=E[:3,:3].T;C[:3,3]=-C[:3,:3]@E[:3,3]
        world_to_camera.append(T);camera_to_world.append(C);intrinsics.append(f['intrinsic'])
W=np.asarray(world_to_camera);C=np.asarray(camera_to_world)
error=float(np.max(np.abs(W@C-np.eye(4))))
if error>1e-4:raise RuntimeError(f'Transform inverse check failed: {error}')
np.savez(r/'cameras.npz',world_to_camera=W,camera_to_world=C,intrinsic=np.asarray(intrinsics),
         time_seconds=np.asarray([f['time_seconds'] for f in m['frames']]))
print(json.dumps({'frames':len(C),'inverse_identity_max_error':error,'camera_parameters_file':'cameras.npz'}))
