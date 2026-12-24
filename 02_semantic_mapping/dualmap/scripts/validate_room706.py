"""Bounded real physics and RGB-D checks for the converted 706 scene."""
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image
from go2_physics import Go2Physics

out=Path('/task/tests/room706');out.mkdir(parents=True,exist_ok=True)
physics=Go2Physics('/task/scenes/706','/workspace/logs/go2_official_stage1_20261017/deployment/policy.ts')
start=time.monotonic()
poses=[]
for i in range(40):
    state=physics.step(dict(dt=.05,command=[0.]*5))
    if i%10==0:poses.append(state['truth_base_pose'])
first=np.array(state['truth_base_pose'])
for i in range(50):state=physics.step(dict(dt=.05,command=[.13,0,0,0,0]))
last=np.array(state['truth_base_pose'])
for i in range(20):state=physics.step(dict(dt=.05,command=[0.]*5))
assert first[2,3]>.2 and last[2,3]>.2
assert np.linalg.norm(last[:2,3]-first[:2,3])>.12,(first,last)
model=physics.model;data=mujoco.MjData(model);data.qpos[:]=state['qpos'];mujoco.mj_forward(model,data)
renderer=mujoco.Renderer(model,height=272,width=480);option=mujoco.MjvOption();option.geomgroup[3]=0
renderer.update_scene(data,camera='robot_rgbd',scene_option=option);rgb=renderer.render().copy()
Image.fromarray(rgb).save(out/'rgb.png');renderer.enable_depth_rendering();depth=renderer.render().copy();renderer.close()
np.savez_compressed(out/'rgbd.npz',rgb=rgb,depth=depth)
assert rgb.std()>8 and np.isfinite(depth).all() and np.median(depth)<15
physics.reset();state=physics.state(force_contacts=True)
result=dict(passed=True,scene='706',geometry_count=model.ngeom,meshes=model.nmesh,actuated_motion=True,standing_pose=first.tolist(),walking_pose=last.tolist(),travel_m=float(np.linalg.norm(last[:2,3]-first[:2,3])),physics_steps=1100,wall_seconds=time.monotonic()-start,rgb_std=float(rgb.std()),depth_median=float(np.median(depth)),source_semantics_used=False)
(out/'validation.json').write_text(json.dumps(result,indent=2));print('ROOM706_VALIDATION '+json.dumps(result))
