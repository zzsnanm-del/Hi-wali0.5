"""Bounded acceptance: dependencies, inventory, dynamics, repeatable reset and full reload."""
import argparse,datetime,hashlib,json,os,sys,traceback
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--package-root',type=Path,default=Path(__file__).resolve().parents[1])
parser.add_argument('--headless',action=argparse.BooleanOptionalAction,default=True)
parser.add_argument('--cycles',type=int,default=3);parser.add_argument('--gpu',type=int,default=0)
parser.add_argument('--output-dir',type=Path,default=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'706scenes'/'validation'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
args=parser.parse_args();sys.argv=[sys.argv[0]]
if args.cycles<1:parser.error('--cycles must be positive')
args.output_dir.mkdir(parents=True,exist_ok=True);result={'passed':False,'package_version':json.loads((args.package_root/'manifest.json').read_text())['version'],'scope':'Portable runtime acceptance, not robot-policy or real-world fidelity validation.'};code=1
from verify_package import verify
verify(args.package_root)
from isaacsim import SimulationApp
app=SimulationApp({'headless':args.headless,'active_gpu':args.gpu,'multi_gpu':False})
try:
    import numpy as np
    from room706 import Room706
    from verify_package import verify
    result['integrity_before']=verify(args.package_root);runtime=Room706(args.package_root,app,headless=args.headless)
    result['asset']=runtime.validate_asset();result['initial_reset']=runtime.validate_reset();result['drop_cycles']=[];result['reset_cycles']=[]
    for cycle in range(args.cycles):
        runtime.drop(.15)
        for _ in range(600):runtime.step(render=False)
        settled=runtime.state();runtime.world.pause();rows=[]
        for d in runtime.free_initial:
            st=settled[d['id']];p=np.array(st['position_m']);target=np.array(d['position_m']);speed=np.linalg.norm(st['velocity'][:3]);assert np.isfinite(p).all() and abs(p[2]-target[2])<.015 and speed<.05,(d['id'],st)
            expected=next(o['mass_kg'] for o in runtime.inventory['objects'] if o['id']==d['id']);assert abs(st['mass_kg']-expected)<1e-5
            rows.append({'id':d['id'],'settled_z_error_m':float(p[2]-target[2]),'linear_speed_m_s':float(speed),'mass_kg':st['mass_kg']})
        result['drop_cycles'].append({'cycle':cycle+1,'objects':rows})
        # A reset must undo explicit pose, quaternion and velocity changes, not just a quiet resting state.
        for i,d in enumerate(runtime.free_initial):
            p=np.array([d['position_m']],np.float32);p[0]+=[-.08,.025,.20];angle=.25+.05*i;q=np.array([[np.cos(angle/2),0,0,np.sin(angle/2)]],np.float32);view=runtime.views[d['id']];view.set_world_poses(positions=p,orientations=q);view.set_velocities(np.array([[-.1,.05,.1,.1,0,.2]],np.float32))
        runtime.world.play()
        for _ in range(20):runtime.step(render=False)
        runtime.reset();result['reset_cycles'].append({'cycle':cycle+1,'objects':runtime.validate_reset()})
    from pxr import Sdf
    probe=runtime.stage.GetDefaultPrim().CreateAttribute('package:sessionResetProbe',Sdf.ValueTypeNames.String);probe.Set('temporary edit');assert probe.Get()=='temporary edit'
    if runtime.door_controller:
        from validate_doors import run_door_checks
        result['hinged_doors']=run_door_checks(runtime)
    runtime.reload();assert not runtime.stage.GetDefaultPrim().HasAttribute('package:sessionResetProbe');result['session_edit_discarded']=True;result['full_reload_reset']=runtime.validate_reset();result['asset_after_reload']=runtime.validate_asset();result['integrity_after']=verify(args.package_root)
    result.update(passed=True,reset_cycles_completed=args.cycles,physics_steps=args.cycles*620,physics_dt_s=runtime.cfg['physics_dt_s'],source_files_unchanged=True,engine='Isaac Sim 5.1 / PhysX CPU / NumPy',headless=args.headless,completed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),python_version=sys.version.split()[0])
    code=0
except Exception:
    result['error']=traceback.format_exc();print(result['error'],flush=True)
finally:
    (args.output_dir/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('706_PACKAGE_VALIDATION '+json.dumps({'passed':result['passed'],'report':str((args.output_dir/'validation.json').resolve())}),flush=True)
    app.close(wait_for_replicator=False)
sys.exit(code)
