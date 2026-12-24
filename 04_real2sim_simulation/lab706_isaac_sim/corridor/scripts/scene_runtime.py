"""MuJoCo dynamics shared by the viewer and command-line entry point."""
import json,math
from pathlib import Path
import numpy as np
import mujoco

class SceneRuntime:
    def __init__(self,root):
        self.root=Path(root).resolve();self.manifest=json.loads((self.root/'scene.json').read_text())
        self.config=json.loads((self.root/'config/physics.json').read_text())
        self.model=mujoco.MjModel.from_xml_path(str(self.root/'models/lab1112.xml'));self.data=mujoco.MjData(self.model)
        self.leaves=self.manifest['leaves'];self.dofs=[];self.qadr=[];self.body_ids=[]
        for leaf in self.leaves:
            j=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,leaf['joint'])
            self.dofs.append(int(self.model.jnt_dofadr[j]));self.qadr.append(int(self.model.jnt_qposadr[j]))
            self.body_ids.append(mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,leaf['body']))
        self.hold=True;self.pushes={};self.reset()
    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model,self.data,0);mujoco.mj_forward(self.model,self.data)
        self.targets=self.data.qpos[self.qadr].copy();self.pushes.clear()
    def angles(self):return np.rad2deg(self.data.qpos[self.qadr])
    def target(self,index,degrees):
        lo,hi=self.leaves[index]['limit_deg'];self.targets[index]=math.radians(np.clip(degrees,lo,hi))
    def push(self,index,torque,duration=.5):self.pushes[index]=(float(torque),self.data.time+duration)
    def step(self,count=1):
        cfg=self.config['door']
        for _ in range(count):
            self.data.qfrc_applied[:]=0
            if self.hold:
                tau=(cfg['optional_pose_hold_kp_Nm_rad']*(self.targets-self.data.qpos[self.qadr])
                     -cfg['optional_pose_hold_kd_Nm_s_rad']*self.data.qvel[self.dofs]
                     +self.data.qfrc_bias[self.dofs])
                self.data.qfrc_applied[self.dofs]=np.clip(tau,-cfg['optional_pose_hold_max_torque_Nm'],cfg['optional_pose_hold_max_torque_Nm'])
            for index,(torque,end) in list(self.pushes.items()):
                if self.data.time<end:self.data.qfrc_applied[self.dofs[index]]+=torque
                else:del self.pushes[index]
            mujoco.mj_step(self.model,self.data)

