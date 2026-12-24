"""Isaac Sim 5.1 runtime. Import only AFTER creating SimulationApp."""
import json
from pathlib import Path
import numpy as np
import omni.usd
import omni.timeline
from pxr import Usd,UsdGeom,UsdLux,UsdPhysics,UsdShade,UsdUtils,Sdf
from isaacsim.core.api import World
from isaacsim.core.prims import RigidPrim
from verify_package import verify,safe_path

def load(root,relative):
    return json.loads(safe_path(root,relative).read_text())

class Room706:
    def __init__(self,root,app,headless=False):
        self.root=Path(root).resolve();verify(self.root);self.app=app;self.headless=headless
        self.manifest=load(self.root,'manifest.json');self.cfg=load(self.root,self.manifest['files']['physics'])
        self.initial=load(self.root,self.manifest['files']['initial_state'])['objects']
        self.inventory=load(self.root,self.manifest['files']['objects'])
        self.cameras=load(self.root,self.manifest['files']['cameras']);self.door_config=load(self.root,self.manifest['files']['doors']) if 'doors' in self.manifest['files'] else None
        hinged={d['body_path'] for d in self.door_config['leaves']} if self.door_config else set()
        self.free_initial=[d for d in self.initial if d['prim_path'] not in hinged]
        self.door_controller=None;self.world=None;self.views={};self._stopped=False
        self.reload()

    def reload(self):
        """Discard the session, reload immutable assets, rebuild simulation bindings."""
        if self.world is not None:
            self.world.stop();World.clear_instance();self.views.clear();self.world=None
        ctx=omni.usd.get_context()
        if ctx.get_stage():ctx.close_stage()
        if not ctx.open_stage(str(safe_path(self.root,self.manifest['files']['entrypoint']))):raise RuntimeError('Unable to open packaged USD')
        self.stage=ctx.get_stage()
        # All runtime, viewer and user-session edits stay outside the immutable source layer.
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        if self.door_config:
            from door_controller import DoorController
            self.door_controller=DoorController(self.stage,self.door_config)
        for _ in range(3):self.app.update()
        self.world=World(physics_dt=self.cfg['physics_dt_s'],rendering_dt=self.cfg['rendering_dt_s'],stage_units_in_meters=1.,physics_prim_path=self.cfg['physics_scene_prim'],set_defaults=False,backend='numpy',device='cpu')
        for d in self.initial:
            view=RigidPrim(prim_paths_expr=d['prim_path'],name=d['id'],reset_xform_properties=False,prepare_contact_sensors=False)
            self.world.scene.add(view);self.views[d['id']]=view
        self.world.reset()
        for d in self.initial:
            self.views[d['id']].set_default_state(positions=np.array([d['position_m']],dtype=np.float32),orientations=np.array([d['orientation_wxyz']],dtype=np.float32),linear_velocities=np.zeros((1,3),np.float32),angular_velocities=np.zeros((1,3),np.float32))
        self.reset()
        if not self.headless:
            # Blender's exported environment references a near-black texture.
            # Use a constant dome on the existing light in the session layer.
            domes=[UsdLux.DomeLight(p) for p in self.stage.Traverse() if p.IsA(UsdLux.DomeLight)]
            light=domes[0] if domes else UsdLux.DomeLight.Define(self.stage,'/ViewerLighting/Dome')
            for other in domes[1:]:other.CreateIntensityAttr(0.)
            light.CreateTextureFileAttr(Sdf.AssetPath(''));light.CreateIntensityAttr(self.cameras['lighting']['dome_intensity']);light.CreateColorAttr((1.,1.,1.));light.CreateExposureAttr(0.);self.camera('overview')

    def reset(self):
        """Reset simulation clock and every configured dynamic pose and velocity."""
        if self.door_controller:self.door_controller.reset()
        self.world.reset()
        for d in self.initial:
            view=self.views[d['id']];view.set_world_poses(positions=np.array([d['position_m']],np.float32),orientations=np.array([d['orientation_wxyz']],np.float32));view.set_velocities(np.zeros((1,6),np.float32))
        self.world.pause();self._stopped=False
        # World.reset performs warm-up steps in 5.1. Keep public episode time
        # relative to that boundary, without mutating private SDK counters.
        self._clock_origin=self.world.current_time
        omni.timeline.get_timeline_interface().set_current_time(0.0)
        return self.state()

    @property
    def elapsed_time_s(self):
        return max(0.0,self.world.current_time-self._clock_origin)

    def state(self):
        result={}
        for d in self.initial:
            view=self.views[d['id']];p,q=view.get_world_poses();v=view.get_velocities()
            result[d['id']]={'position_m':np.asarray(p)[0].tolist(),'orientation_wxyz':np.asarray(q)[0].tolist(),'velocity':np.asarray(v)[0].tolist(),'mass_kg':float(np.asarray(view.get_masses()).reshape(-1)[0])}
        return result

    def toggle(self):
        if self.world.is_playing():self.world.pause()
        else:
            if self.world.is_stopped():self.reset()
            self.world.play()

    def drop(self,height=.15):
        self.reset()
        for d in self.free_initial:
            p=np.array([d['position_m']],np.float32);p[:,2]+=height;self.views[d['id']].set_world_poses(positions=p)
        self.world.play()

    def step(self,render=False):
        self.world.step(render=render)

    def door_angles(self):
        import math
        states=self.state()
        return {leaf['id']:math.degrees(2.*math.atan2(states[leaf['id']]['orientation_wxyz'][3],states[leaf['id']]['orientation_wxyz'][0])) for leaf in self.door_config['leaves']} if self.door_config else {}

    def camera(self,name):
        from isaacsim.core.utils.viewports import set_camera_view
        c=self.cameras['views'][name];set_camera_view(eye=np.array(c['eye_m']),target=np.array(c['target_m']))

    def toggle_walls(self):
        for obj in self.inventory['objects']:
            if obj['category']=='wall':
                for path in obj['components']:
                    imageable=UsdGeom.Imageable(self.stage.GetPrimAtPath(path));current=imageable.GetVisibilityAttr().Get();imageable.CreateVisibilityAttr().Set('inherited' if current=='invisible' else 'invisible')

    def validate_asset(self):
        layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(self.root/self.manifest['files']['entrypoint']))
        if unresolved:raise AssertionError(f'Unresolved asset dependencies: {unresolved}')
        for x in [layer.identifier for layer in layers]+list(assets):
            if not Path(x).resolve().is_relative_to(self.root):raise AssertionError(f'External dependency: {x}')
        stage=Usd.Stage.Open(str(self.root/self.manifest['files']['entrypoint']));assert UsdGeom.GetStageMetersPerUnit(stage)==1.;assert UsdGeom.GetStageUpAxis(stage)=='Z'
        comp=load(self.root,self.manifest['files']['components'])['components'];cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']);colliders=0
        for d in comp:
            p=stage.GetPrimAtPath(d['prim_path']);assert p and p.IsA(UsdGeom.Mesh),d['prim_path'];box=cache.ComputeWorldBound(p).ComputeAlignedRange();actual=np.array([[box.GetMin()[i],box.GetMax()[i]] for i in range(3)]);assert np.allclose(actual,d['world_bounds_m'],atol=2e-5),d['prim_path']
            collision=p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False;assert collision==d['collision_enabled'];colliders+=collision
            if collision:
                mat,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial('physics');assert str(mat.GetPath())==d['physics_material']
        for d in self.cfg['materials']:
            api=UsdPhysics.MaterialAPI(stage.GetPrimAtPath(d['prim_path']))
            for key,attr in [('static_friction',api.GetStaticFrictionAttr()),('dynamic_friction',api.GetDynamicFrictionAttr()),('restitution',api.GetRestitutionAttr())]:assert abs(attr.Get()-d[key])<1e-6
        bodies=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)];assert len(bodies)==len(self.initial)
        for d in self.inventory['objects']:
            if d['motion']=='dynamic':assert abs(UsdPhysics.MassAPI(stage.GetPrimAtPath(d['rigid_body_prim'])).GetMassAttr().Get()-d['mass_kg'])<1e-6
        gravity=UsdPhysics.Scene(stage.GetPrimAtPath(self.cfg['physics_scene_prim']));assert abs(gravity.GetGravityMagnitudeAttr().Get()-self.cfg['gravity_m_s2'])<1e-5
        if self.door_config:
            for leaf in self.door_config['leaves']:
                joint=UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(leaf['joint_path']));assert joint and joint.GetAxisAttr().Get()=='Z'
                assert [str(x) for x in joint.GetBody1Rel().GetTargets()]==[leaf['body_path']]
                assert abs(joint.GetLowerLimitAttr().Get()-leaf['limits_deg'][0])<1e-6 and abs(joint.GetUpperLimitAttr().Get()-leaf['limits_deg'][1])<1e-6
        return {'passed':True,'meshes_checked':len(comp),'colliders_checked':int(colliders),'dynamic_bodies':len(bodies),'dependency_files':len(layers)+len(assets),'unresolved_dependencies':[],'source_assets_unchanged':True}

    def validate_reset(self):
        checks=[]
        for d in self.initial:
            st=self.state()[d['id']];pos=np.array(st['position_m']);q=np.array(st['orientation_wxyz']);targetq=np.array(d['orientation_wxyz']);qerr=min(np.max(abs(q-targetq)),np.max(abs(q+targetq)))
            error=float(np.max(abs(pos-np.array(d['position_m']))));speed=float(np.max(np.abs(st['velocity'])));assert error<2e-5 and qerr<2e-5 and speed<2e-5,(d['id'],st)
            checks.append({'id':d['id'],'max_position_error_m':error,'quaternion_error':float(qerr),'max_velocity':speed})
        assert self.elapsed_time_s<1e-8,self.elapsed_time_s
        assert abs(omni.timeline.get_timeline_interface().get_current_time())<1e-8
        assert not self.world.is_playing()
        return checks
