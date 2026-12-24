"""Physical hinge acceptance: limits, force-driven motion, contact and passage."""

def run_door_checks(runtime):
    import math
    import numpy as np
    from pxr import Gf,UsdGeom,UsdPhysics,PhysxSchema
    from isaacsim.core.prims import RigidPrim
    cfg=runtime.door_config
    assert cfg is not None
    probe_path='/DoorValidation/Probe'
    probe=UsdGeom.Sphere.Define(runtime.stage,probe_path);probe.CreateRadiusAttr(.055)
    probe.AddTranslateOp().Set(Gf.Vec3d(0.,0.,5.));probe.AddOrientOp().Set(Gf.Quatf(1.))
    UsdPhysics.CollisionAPI.Apply(probe.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(probe.GetPrim())
    UsdPhysics.MassAPI.Apply(probe.GetPrim()).CreateMassAttr(.25)
    PhysxSchema.PhysxRigidBodyAPI.Apply(probe.GetPrim()).CreateDisableGravityAttr(True)
    collision=PhysxSchema.PhysxCollisionAPI.Apply(probe.GetPrim());collision.CreateContactOffsetAttr(.002);collision.CreateRestOffsetAttr(0.)
    view=RigidPrim(probe_path,name='DoorContactProbe',reset_xform_properties=False,prepare_contact_sensors=False)
    runtime.world.scene.add(view);runtime.reset()
    def place(x,y,z=1.,velocity=0.):
        view.set_world_poses(positions=np.array([[x,y,z]],np.float32),orientations=np.array([[1.,0.,0.,0.]],np.float32))
        view.set_velocities(np.array([[0.,velocity,0.,0.,0.,0.]],np.float32))
    def steps(n):
        runtime.world.play()
        for _ in range(n):runtime.step(render=False)
    place(0.,0.,5.)
    runtime.door_controller.command(1.);steps(1000)
    opened=runtime.door_angles()
    for leaf in cfg['leaves']:
        assert abs(opened[leaf['id']]-90*leaf['opening_sign'])<3.,('opening',leaf['id'],opened)
    # Releasing the motor permits an external torque to move the leaf.
    runtime.door_controller.release();angles_before=dict(opened)
    runtime.world.play()
    for _ in range(300):
        for leaf in cfg['leaves']:
            runtime.views[leaf['id']].apply_forces_and_torques_at_pos(torques=np.array([[0.,0.,-leaf['opening_sign']*8.]],np.float32),is_global=True)
        runtime.step(render=False)
    pushed=runtime.door_angles()
    for leaf in cfg['leaves']:
        assert abs(pushed[leaf['id']])<abs(angles_before[leaf['id']])-5.,('passive_motion',pushed)
    # Drive past the allowed opening; solver-enforced mechanical stops must hold.
    runtime.door_controller.command(1.)
    for leaf in cfg['leaves']:
        runtime.door_controller.drives[leaf['id']].GetTargetPositionAttr().Set(130.*leaf['opening_sign'])
    steps(1200);limited=runtime.door_angles()
    for leaf in cfg['leaves']:
        value=limited[leaf['id']]*leaf['opening_sign'];stop=max(abs(v) for v in leaf['limits_deg']);assert stop-3.<value<stop+2.,('joint_limit',limited)
    runtime.door_controller.command(0.);steps(1200);closed=runtime.door_angles()
    for leaf in cfg['leaves']:assert abs(closed[leaf['id']])<2.,('closing',closed)
    passages=[]
    for opening in cfg['openings']:
        xs=[(opening['x_min_m']+opening['x_max_m'])/2] if opening['kind']=='single' else [opening['x_min_m']+.42,opening['x_max_m']-.42]
        plane=opening['wall_inner_y_m']-.025
        for x in xs:
            place(x,plane-.6,velocity=1.);max_y=-1e9;steps_count=220
            runtime.world.play()
            for _ in range(steps_count):
                runtime.step(render=False);pos=view.get_world_poses()[0][0];max_y=max(max_y,float(pos[1]))
            assert max_y<plane-.03,('closed_barrier',opening['id'],x,max_y,plane)
            passages.append({'opening':opening['id'],'x_m':x,'closed_max_y_m':max_y,'door_plane_y_m':plane})
            place(0.,0.,5.)
    runtime.door_controller.command(1.);steps(1200)
    for item in passages:
        place(item['x_m'],item['door_plane_y_m']-.6,velocity=1.);steps(240)
        position=view.get_world_poses()[0][0]
        assert position[1]>item['door_plane_y_m']+.35,('open_passage',item,position)
        item['open_final_y_m']=float(position[1]);item['passed']=True;place(0.,0.,5.)
    for leaf in cfg['leaves']:
        actual=np.array(runtime.state()[leaf['id']]['position_m']);expected=np.array(leaf['hinge_position_m'])
        assert np.max(abs(actual-expected))<.003,('hinge_anchor',leaf['id'],actual,expected)
    runtime.reset();reset=runtime.validate_reset()
    return {'passed':True,'hinges':3,'driven_open_angles_deg':opened,'passive_torque_push_angles_deg':pushed,'limited_angles_deg':limited,'driven_closed_angles_deg':closed,'passages':passages,'reset':reset,'physics_dt_s':runtime.cfg['physics_dt_s'],'scope':'PhysX dynamics, not keyframed animation; probe passage is not robot-policy validation.'}

if __name__=='__main__':
    import argparse,json,os,sys,traceback
    from pathlib import Path
    parser=argparse.ArgumentParser();parser.add_argument('--package-root',type=Path,default=Path(__file__).resolve().parents[1]);parser.add_argument('--headless',action=argparse.BooleanOptionalAction,default=True);parser.add_argument('--output-dir',type=Path,default=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'706scenes'/'door_validation')
    args=parser.parse_args();sys.argv=[sys.argv[0]];args.output_dir.mkdir(parents=True,exist_ok=True)
    from verify_package import verify
    verify(args.package_root)
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':args.headless,'multi_gpu':False});code=1;result={'passed':False}
    try:
        from room706 import Room706
        runtime=Room706(args.package_root,app,headless=args.headless);runtime.validate_asset()
        result=run_door_checks(runtime);runtime.reload();runtime.validate_reset();runtime.validate_asset();verify(args.package_root);result['full_reload_and_integrity']=True;code=0
    except Exception:result['error']=traceback.format_exc();print(result['error'],flush=True)
    finally:
        (args.output_dir/'doors_validation.json').write_text(json.dumps(result,indent=2)+'\n');print('706_DOORS_VALIDATION '+json.dumps({'passed':result['passed'],'report':str(args.output_dir/'doors_validation.json')}),flush=True);app.close(wait_for_replicator=False)
    sys.exit(code)
