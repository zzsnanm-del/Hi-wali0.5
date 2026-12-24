"""Force-limited PhysX door motors; USD angles are degrees, never pose animation."""
from pxr import UsdPhysics

class DoorController:
    def __init__(self,stage,config):
        self.stage=stage;self.config=config
        self.drives={leaf['id']:UsdPhysics.DriveAPI(stage.GetPrimAtPath(leaf['joint_path']),'angular') for leaf in config['leaves']}
        if not all(self.drives.values()):raise ValueError('A configured angular drive is missing')

    def command(self,fraction):
        fraction=max(0.,min(1.,float(fraction)));cfg=self.config['actuation']
        for leaf in self.config['leaves']:
            drive=self.drives[leaf['id']]
            drive.GetStiffnessAttr().Set(cfg['servo_stiffness']);drive.GetDampingAttr().Set(cfg['servo_damping']);drive.GetMaxForceAttr().Set(cfg['servo_max_torque_nm'])
            drive.GetTargetPositionAttr().Set(fraction*cfg['open_angle_deg']*leaf['opening_sign']);drive.GetTargetVelocityAttr().Set(0.)

    def release(self):
        cfg=self.config['actuation']
        for drive in self.drives.values():
            drive.GetStiffnessAttr().Set(0.);drive.GetDampingAttr().Set(cfg['passive_damping']);drive.GetMaxForceAttr().Set(cfg['passive_max_torque_nm']);drive.GetTargetVelocityAttr().Set(0.)

    def reset(self):
        self.release()
        for drive in self.drives.values():drive.GetTargetPositionAttr().Set(0.)
