"""Isaac Sim 5.1 authoring, bounded PhysX verification and interactive launch.
Run via launch_isaac.sh. No installation or download is performed.
"""
import argparse,json,math,sys
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument('--build',action='store_true')
p.add_argument('--validate',action='store_true')
p.add_argument('--headless',action='store_true')
p.add_argument('--seconds',type=float,default=3)
p.add_argument('--points',action='store_true',help='Show registered Gaussian centres, not native splat rendering')
a=p.parse_args();root=a.root.resolve()
if a.validate:(root/'reports/isaac_physx_validation.json').unlink(missing_ok=True)
if a.build:(root/'reports/isaac_build_success.json').unlink(missing_ok=True)
from isaacsim import SimulationApp
app=SimulationApp({'headless':a.headless or a.build or a.validate,'width':1440,'height':900})
try:
    import numpy as np
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,UsdLux,PhysxSchema,Gf,Sdf,Vt
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicSphere,DynamicCuboid
    from isaacsim.core.utils.stage import open_stage
    data=json.loads((root/'scene.json').read_text())
    cfg=json.loads((root/'config/physics.json').read_text())
    icfg=json.loads((root/'config/isaac_physics.json').read_text())
    model=root/'models/lab1112_isaac.usda'

    def build():
        stage=Usd.Stage.CreateNew(str(model))
        stage.GetRootLayer().subLayerPaths=['lab1112.usda']
        stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
        UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdPhysics.SetStageKilogramsPerUnit(stage,1.)
        ps=PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/PhysicsScene'))
        ps.CreateEnableCCDAttr(True);ps.CreateEnableStabilizationAttr(True)
        ps.CreateEnableGPUDynamicsAttr(False);ps.CreateBroadphaseTypeAttr('MBP')
        ps.CreateTimeStepsPerSecondAttr(120)
        for r in data['leaves']:
            b=PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath('/World/Doors/'+r['id']))
            b.CreateEnableCCDAttr(True);b.CreateSolverPositionIterationCountAttr(16);b.CreateSolverVelocityIterationCountAttr(4)
            joint=stage.GetPrimAtPath('/World/Joints/'+r['joint'])
            # PhysX jointFriction is a load-dependent coefficient, NOT a torque in N m.
            # Passive resistance is mapped explicitly to a velocity drive below.
            d=UsdPhysics.DriveAPI(joint,'angular')
            d.CreateStiffnessAttr(icfg['pose_hold_stiffness_Nm_per_rad']*math.pi/180)
            d.CreateDampingAttr((icfg['pose_hold_damping_Nm_s_per_rad']+icfg['passive_hinge_damping_Nm_s_per_rad'])*math.pi/180)
            d.CreateMaxForceAttr(icfg['pose_hold_max_torque_Nm'])
            joint.CreateAttribute('scenePackage:dryFrictionMapping',Sdf.ValueTypeNames.String).Set('Not mapped: 3 Nm MuJoCo dry torque is not PhysX jointFriction coefficient. Active angular viscous damping is 6 Nm s/rad.')
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                col=PhysxSchema.PhysxCollisionAPI.Apply(prim)
                col.CreateContactOffsetAttr(.002);col.CreateRestOffsetAttr(0.)
        for name in cfg['materials']:
            m=PhysxSchema.PhysxMaterialAPI.Apply(stage.GetPrimAtPath('/World/Materials/'+name))
            m.CreateFrictionCombineModeAttr('average');m.CreateRestitutionCombineModeAttr('min')
        light=UsdLux.DomeLight.Define(stage,'/World/Lighting/Dome');light.CreateIntensityAttr(650)
        sun=UsdLux.DistantLight.Define(stage,'/World/Lighting/Sun');sun.CreateIntensityAttr(1500)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(35,-25,10))
        ref=UsdGeom.Xform.Define(stage,'/World/Reference3DGS')
        ref.GetPrim().GetPayloads().AddPayload('../assets/gaussians/centres.usdc','/GaussianCentres')
        ref.CreateVisibilityAttr('invisible')
        ref.GetPrim().CreateAttribute('scenePackage:renderMode',Sdf.ValueTypeNames.String).Set('Full 481791 registered centres, point preview only. True covariance/opacity splatting: scripts/view_gaussians.py. Original PLY includes full SH.')
        b=np.array(data['bounds_m']);target=b.mean(axis=0);eye=target+np.array([27,-31,38])
        camera=UsdGeom.Camera.Define(stage,'/World/OverviewCamera')
        view=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse()
        UsdGeom.Xformable(camera).AddTransformOp().Set(view)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.03,1000));camera.CreateFocalLengthAttr(24)
        stage.GetRootLayer().customLayerData={'package':'lab1112_isaacsim_scene','scale_status':'provisional','3dgs':'visual reference only; never physics geometry'}
        stage.GetRootLayer().Save()
        entry=Usd.Stage.CreateNew(str(root/'scene.usda'))
        entry.GetRootLayer().subLayerPaths=['models/lab1112_isaac.usda']
        entry.SetDefaultPrim(entry.GetPrimAtPath('/World'));UsdGeom.SetStageUpAxis(entry,'Z');UsdGeom.SetStageMetersPerUnit(entry,1.)
        UsdPhysics.SetStageKilogramsPerUnit(entry,1.);entry.GetRootLayer().Save()

    if a.build:
        gs=np.load(root/'assets/gaussians/aligned_gaussians.npz')
        scale=data['scale_m_per_source_unit'] if 'scale_m_per_source_unit' in data else 3.500160770589251
        gstage=Usd.Stage.CreateNew(str(root/'assets/gaussians/centres.usdc'))
        pts=UsdGeom.Points.Define(gstage,'/GaussianCentres');gstage.SetDefaultPrim(pts.GetPrim())
        pts.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((gs['xyz']*scale).astype('float32')))
        pts.CreateWidthsAttr([.012]);pts.SetWidthsInterpolation('constant')
        pts.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy((gs['rgb']/255.).astype('float32')))
        pts.CreateDisplayOpacityPrimvar('vertex').Set(Vt.FloatArray.FromNumpy(gs['alpha'].reshape(-1).astype('float32')))
        UsdGeom.SetStageUpAxis(gstage,'Z');UsdGeom.SetStageMetersPerUnit(gstage,1.);gstage.GetRootLayer().Save()
        build();(root/'reports/isaac_build_success.json').write_text(json.dumps({'passed':True,'gaussian_centres':len(gs['xyz'])}));print('ISAAC_PACKAGE_AUTHORED',model,flush=True)
    else:
        if not open_stage(str(root/'scene.usda')):raise RuntimeError('Stage failed to open')
        stage=omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if a.points:UsdGeom.Imageable(stage.GetPrimAtPath('/World/Reference3DGS')).MakeVisible()
        world=World(physics_dt=1/120,rendering_dt=1/60,stage_units_in_meters=1.,physics_prim_path='/World/PhysicsScene')
        def quat_mult(q,r):
            return np.r_[q[0]*r[0]-np.dot(q[1:],r[1:]),q[0]*r[1:]+r[0]*q[1:]+np.cross(q[1:],r[1:])]
        def pose(r):
            import omni.physx
            t=omni.physx.get_physx_interface().get_rigidbody_transformation('/World/Doors/'+r['id'])
            q=np.array(t['rotation']);q=np.r_[q[3],q[:3]]
            qc=np.array(r['closed_quat_wxyz']);qc[1:]*=-1
            dq=quat_mult(qc,q);ang=np.rad2deg(2*np.arctan2(dq[3],dq[0]))*r['axis_sign'];ang=(ang+180)%360-180
            return ang,np.array(t['position'])
        def steps(n):
            for _ in range(n):world.step(render=False)
        if a.validate:
            tests={};balls=[]
            def volume(rec):
                vertices=[list(map(float,l.split()[1:4])) for l in (root/rec['visual_mesh']).read_text().splitlines() if l.startswith('v ')]
                return np.prod(np.ptp(np.array(vertices),axis=0))
            wall=max((r for r in data['static'] if r['role']=='wall' and r['normal'] is not None),key=volume)
            normal=np.array(wall['normal']);normal/=np.linalg.norm(normal);center=np.array(wall['position_m'])
            wallball=world.scene.add(DynamicSphere(prim_path='/World/TestProbes/Wall',name='wall_probe',position=center+normal*.8,radius=.1,mass=1.))
            PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath('/World/TestProbes/Wall')).CreateDisableGravityAttr(True)
            for i,v in enumerate(data['floor_test_points']):
                xy=v['point_m'][:2]
                balls.append(world.scene.add(DynamicSphere(prim_path='/World/TestProbes/Drop_'+str(i),name='drop_'+str(i),position=np.array([*xy,1.]),radius=.1,mass=1.)))
            world.reset();wallball.set_linear_velocity(-normal*1.2);steps(1)
            before=[pose(r) for r in data['leaves']]
            assert abs(next(before[i][0] for i,r in enumerate(data['leaves']) if r['door_id']=='door_03')+43.4)<1
            steps(359)
            after=[pose(r) for r in data['leaves']]
            drift=max(abs(x[0]-y[0]) for x,y in zip(before,after))
            anchor=max(float(np.linalg.norm(x[1]-np.array(r['position_m']))) for x,r in zip(after,data['leaves']))
            assert drift<3 and anchor<.005,(drift,anchor)
            tests['initial_state_3s']={'passed':True,'max_door_angle_drift_deg':float(drift),'max_hinge_position_error_m':anchor,'door03_deg':float(next(after[i][0] for i,r in enumerate(data['leaves']) if r['door_id']=='door_03'))}
            drops=[]
            for ball,rec in zip(balls,data['floor_test_points']):
                pos,_=ball.get_world_pose();z=float(pos[2]);assert abs(z-.1)<.01,(rec['id'],z)
                drops.append({'floor':rec['id'],'rest_center_z_m':z})
            tests['floor_drop_five_regions']={'passed':True,'radius_m':.1,'results':drops}
            wallpos,_=wallball.get_world_pose();distance=float(np.dot(wallpos-center,normal))
            assert .08<distance<.5,distance
            tests['wall_impact']={'passed':True,'wall':wall['id'],'initial_signed_distance_m':.8,'launch_velocity_m_s':1.2,'final_signed_distance_m':distance,'tunnelled':False}
            r=next(r for r in data['leaves'] if r['door_id']=='door_03')
            j=UsdPhysics.DriveAPI(stage.GetPrimAtPath('/World/Joints/'+r['joint']),'angular')
            start=pose(r)[0];j.GetTargetPositionAttr().Set(-80.);steps(360);end,hinge=pose(r)
            assert abs(end-start)>10 and abs(end+80)<8,(start,end)
            tests['driven_hinge_motion']={'passed':True,'start_deg':float(start),'target_deg':-80,'end_deg':float(end),'hinge_position_error_m':float(np.linalg.norm(hinge-np.array(r['position_m'])))}
            j.GetTargetPositionAttr().Set(-150.);steps(480);limit=pose(r)[0]
            assert -116<limit<-110,limit
            tests['physical_lower_limit']={'passed':True,'command_deg':-150,'limit_deg':-115,'actual_deg':float(limit)}
            j.GetTargetPositionAttr().Set(30.);steps(480);upper=pose(r)[0]
            assert -1<upper<1,upper
            tests['physical_upper_limit']={'passed':True,'command_deg':30,'limit_deg':0,'actual_deg':float(upper)}
            j.GetTargetPositionAttr().Set(r['initial_angle_deg']);world.reset();steps(1)
            reset=pose(r)[0];assert abs(reset+43.4)<1,reset
            tests['reset']={'passed':True,'door03_deg':float(reset)}
            result={'engine':'Isaac Sim 5.1.0 / PhysX','runtime_tested':True,'all_passed':True,'tests':tests,'counts':data['counts'],
                    'limitations':['Scale is provisional; material/mass parameters are estimates.','PhysX uses angular viscous damping; MuJoCo 3 Nm dry hinge friction is not silently mapped to PhysX jointFriction.','Original full-SH 3DGS included; Isaac 5.1 preview is registered points, not native Gaussian rendering.','No robot locomotion test or real-world mass calibration performed.']}
            (root/'reports/isaac_physx_validation.json').write_text(json.dumps(result,indent=2));print('ISAAC_PHYSX_PASS',json.dumps(result),flush=True)
            world.stop()
        else:
            world.reset()
            if not a.headless:
                from omni.kit.viewport.utility import get_active_viewport
                get_active_viewport().set_active_camera('/World/OverviewCamera')
                import omni.ui as ui
                window=ui.Window('LAB1112 Scene Controls',width=370,height=190)
                def reset_scene():
                    for r in data['leaves']:
                        d=UsdPhysics.DriveAPI(stage.GetPrimAtPath('/World/Joints/'+r['joint']),'angular')
                        d.GetTargetPositionAttr().Set(r['initial_angle_deg']);d.GetStiffnessAttr().Set(icfg['pose_hold_stiffness_Nm_per_rad']*math.pi/180)
                        d.GetDampingAttr().Set((icfg['pose_hold_damping_Nm_s_per_rad']+icfg['passive_hinge_damping_Nm_s_per_rad'])*math.pi/180)
                    world.reset()
                with window.frame:
                    with ui.VStack():
                        ui.Label('PhysX: 29 hinged door leaves / static architecture')
                        ui.Button('Reset saved door poses',clicked_fn=reset_scene)
                        def passive():
                            for r in data['leaves']:
                                d=UsdPhysics.DriveAPI(stage.GetPrimAtPath('/World/Joints/'+r['joint']),'angular')
                                d.GetStiffnessAttr().Set(0.);d.GetTargetVelocityAttr().Set(0.);d.GetDampingAttr().Set(icfg['passive_hinge_damping_Nm_s_per_rad']*math.pi/180)
                        ui.Button('Release all doors (passive viscous hinges)',clicked_fn=passive)
                        ui.Button('Toggle 3DGS centres (point preview)',clicked_fn=lambda: UsdGeom.Imageable(stage.GetPrimAtPath('/World/Reference3DGS')).GetVisibilityAttr().Set('inherited' if UsdGeom.Imageable(stage.GetPrimAtPath('/World/Reference3DGS')).GetVisibilityAttr().Get()=='invisible' else 'invisible'))
                        ui.Label('True splats: launch_gaussians.sh (Viser)')
                while app.is_running():world.step(render=True)
            else:
                from pxr import UsdUtils
                layers,assets,missing=UsdUtils.ComputeAllDependencies(str(root/'scene.usda'))
                assert not missing,list(map(str,missing))
                steps(round(a.seconds*120))
                smoke={'all_passed':True,'engine':'Isaac Sim 5.1 / PhysX','simulation_seconds':a.seconds,'resolved_layers':len(layers),'missing_assets':list(map(str,missing)),'metres_per_unit':UsdGeom.GetStageMetersPerUnit(stage),'up_axis':UsdGeom.GetStageUpAxis(stage)}
                (root/'reports/isaac_smoke.json').write_text(json.dumps(smoke,indent=2));print('ISAAC_HEADLESS_DONE',json.dumps(smoke),flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush();sys.stderr.flush()
    raise
finally:
    app.close()
