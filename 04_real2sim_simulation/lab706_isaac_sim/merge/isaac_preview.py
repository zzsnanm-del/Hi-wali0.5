"""Bounded PhysX smoke test or GUI launch of the trial composition."""
import argparse,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--headless',action='store_true');p.add_argument('--seconds',type=float,default=1.);p.add_argument('--scaled',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1]
report_path=root/('reports/physx_smoke_scaled.json' if a.scaled else 'reports/physx_smoke.json')
if a.headless:report_path.unlink(missing_ok=True)
from isaacsim import SimulationApp
app=SimulationApp({'headless':a.headless})
try:
    import numpy as np
    from pxr import UsdGeom,UsdPhysics
    import omni.usd,omni.physx
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import open_stage
    entry='scene_scaled_styled.usda' if a.scaled else 'scene_styled.usda'
    if not (root/entry).exists():entry='scene_scaled.usda' if a.scaled else 'scene.usda'
    assert open_stage(str(root/entry))
    stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
    world=World(physics_dt=1/120,stage_units_in_meters=1.,physics_prim_path='/World/Corridor/PhysicsScene')
    world.reset();physx=omni.physx.get_physx_interface()
    paths=['/World/Room706/Asset/BLACK_CASE_0'+str(i)+'/BLACK_CASE_0'+str(i)+'_Body' for i in [1,2,3]]
    def position(path):return np.array(physx.get_rigidbody_transformation(path)['position'])
    before=[position(v) for v in paths]
    if a.headless:
        for _ in range(round(120*a.seconds)):world.step(render=False)
        after=[position(v) for v in paths];movement=[float(np.linalg.norm(x-y)) for x,y in zip(before,after)]
        assert all(np.isfinite(v).all() for v in after) and max(movement)<.3,movement
        bodies=sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse());joints=sum(p.IsA(UsdPhysics.RevoluteJoint) for p in stage.Traverse())
        assert bodies==32 and joints==29,(bodies,joints)
        report={'passed':True,'engine':'Isaac Sim 5.1 / PhysX','simulation_seconds':a.seconds,'rigid_bodies':bodies,'hinges':joints,'room_case_displacements_m':movement,'scope':'Bounded stability smoke check only; second-door alignment and robot passage not validated.'}
        report_path.write_text(json.dumps(report,indent=2));print('MERGE_PHYSX_READY',json.dumps(report),flush=True)
        world.stop()
    else:
        from omni.kit.viewport.utility import get_active_viewport
        get_active_viewport().set_active_camera('/World/PreviewCamera')
        while app.is_running():world.step(render=True)
except BaseException:
    import traceback
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();raise
finally:app.close()
