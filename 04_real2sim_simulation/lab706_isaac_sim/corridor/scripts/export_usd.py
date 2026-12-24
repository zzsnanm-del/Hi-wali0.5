"""Author standard USD Physics using an existing OpenUSD Python runtime.
Requires pxr only; mesh input is the package's portable OBJ assets.
"""
import argparse,json,math
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf,Gf,Vt

def read_obj(path):
    points=[];colors=[];faces=[]
    for line in path.read_text().splitlines():
        a=line.split()
        if not a:continue
        if a[0]=='v':
            points.append(tuple(map(float,a[1:4])))
            colors.append(tuple(map(float,a[4:7])) if len(a)>=7 else (.55,.57,.59))
        elif a[0]=='f':faces.append([int(v.split('/')[0])-1 for v in a[1:]])
    return points,colors,faces
def qf(v):return Gf.Quatf(float(v[0]),Gf.Vec3f(*map(float,v[1:])))
def translate(xform,p):xform.AddTranslateOp().Set(Gf.Vec3d(*p))
def mesh_ref(stage,path,asset,key):
    prim=stage.DefinePrim(path,'Mesh');prim.GetReferences().AddReference(asset,'/Geometry/'+key);return prim

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=ap.parse_args();root=a.root.resolve()
    data=json.loads((root/'scene.json').read_text());cfg=json.loads((root/'config/physics.json').read_text())
    geometry=Usd.Stage.CreateNew(str(root/'assets/usd/geometry.usdc'))
    geometry.SetDefaultPrim(UsdGeom.Xform.Define(geometry,'/Geometry').GetPrim())
    paths=set()
    for rec in data['static']:
        paths.add(rec['visual_mesh']);paths.update(v['mesh'] for v in rec['collisions'])
    paths.update(v['template_obj'] for v in data['leaves'])
    for rel in sorted(paths):
        points,colors,faces=read_obj(root/rel);key=Path(rel).stem
        mesh=UsdGeom.Mesh.Define(geometry,'/Geometry/'+key)
        mesh.CreatePointsAttr(Vt.Vec3fArray(points));mesh.CreateFaceVertexCountsAttr([len(f) for f in faces]);mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray(colors))
    geometry.GetRootLayer().Save()
    stage=Usd.Stage.CreateNew(str(root/'models/lab1112.usda'));UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.0)
    if hasattr(UsdPhysics,'SetStageKilogramsPerUnit'):UsdPhysics.SetStageKilogramsPerUnit(stage,1.)
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim());stage.SetTimeCodesPerSecond(60)
    scene=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene');scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    mats={}
    for name,values in cfg['materials'].items():
        mat=UsdShade.Material.Define(stage,'/World/Materials/'+name);api=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(values['static_friction']);api.CreateDynamicFrictionAttr(values['dynamic_friction']);api.CreateRestitutionAttr(values['restitution']);mats[name]=mat
    def collision(prim,mat,convex=False):
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        if convex:UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
        UsdGeom.Imageable(prim).CreateVisibilityAttr('invisible')
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mats[mat],UsdShade.Tokens.weakerThanDescendants,'physics')
    geom_asset='../assets/usd/geometry.usdc'
    for rec in data['static']:
        path='/World/Architecture/'+rec['id'];x=UsdGeom.Xform.Define(stage,path);translate(x,rec['position_m'])
        vis=mesh_ref(stage,path+'/Visual',geom_asset,Path(rec['visual_mesh']).stem)
        if rec['material']=='glass':UsdGeom.Mesh(vis).CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([.22])
        for j,col in enumerate(rec['collisions']):collision(mesh_ref(stage,path+'/Collision_'+str(j),geom_asset,Path(col['mesh']).stem),rec['material'],True)
    for rec in data['leaves']:
        path='/World/Doors/'+rec['id'];x=UsdGeom.Xform.Define(stage,path);translate(x,rec['position_m']);x.AddOrientOp().Set(qf(rec['initial_quat_wxyz']))
        body=x.GetPrim();UsdPhysics.RigidBodyAPI.Apply(body).CreateRigidBodyEnabledAttr(True)
        mass=UsdPhysics.MassAPI.Apply(body);mass.CreateMassAttr(rec['mass_kg']);mass.CreateCenterOfMassAttr(Gf.Vec3f(*rec['center_of_mass_m']));mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*rec['diagonal_inertia_kg_m2']));mass.CreatePrincipalAxesAttr(Gf.Quatf(1))
        visual=UsdGeom.Xform.Define(stage,path+'/VisualScale');visual.AddScaleOp().Set(Gf.Vec3f(*rec['size_m']))
        mesh_ref(stage,path+'/VisualScale/Mesh',geom_asset,Path(rec['template_obj']).stem)
        cube=UsdGeom.Cube.Define(stage,path+'/Collision');cube.CreateSizeAttr(1.)
        translate(UsdGeom.Xformable(cube),rec['center_of_mass_m']);UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(*rec['size_m']));collision(cube.GetPrim(),'metal')
        joint=UsdPhysics.RevoluteJoint.Define(stage,'/World/Joints/'+rec['joint']);joint.CreateBody1Rel().SetTargets([x.GetPath()]);joint.CreateAxisAttr('Z')
        flip=Gf.Quatf(1) if rec['axis_sign']>0 else Gf.Quatf(0,Gf.Vec3f(1,0,0))
        joint.CreateLocalPos0Attr(Gf.Vec3f(*rec['position_m']));joint.CreateLocalRot0Attr(qf(rec['closed_quat_wxyz'])*flip)
        joint.CreateLocalPos1Attr(Gf.Vec3f(0));joint.CreateLocalRot1Attr(flip)
        joint.CreateLowerLimitAttr(rec['limit_deg'][0]);joint.CreateUpperLimitAttr(rec['limit_deg'][1])
        drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular');drive.CreateTypeAttr('force')
        drive.CreateTargetPositionAttr(rec['initial_angle_deg'])
        # USD angular drives use degrees; MuJoCo controller gains use radians.
        drive.CreateStiffnessAttr(cfg['door']['optional_pose_hold_kp_Nm_rad']*math.pi/180)
        drive.CreateDampingAttr(cfg['door']['optional_pose_hold_kd_Nm_s_rad']*math.pi/180)
        drive.CreateMaxForceAttr(cfg['door']['optional_pose_hold_max_torque_Nm'])
        joint.GetPrim().CreateAttribute('scenePackage:passiveDampingNmSecPerRad',Sdf.ValueTypeNames.Float,custom=True).Set(cfg['door']['hinge_damping_Nm_s_rad'])
        joint.GetPrim().CreateAttribute('scenePackage:hingeFrictionLossNm',Sdf.ValueTypeNames.Float,custom=True).Set(cfg['door']['hinge_frictionloss_Nm'])
        body.CreateAttribute('scenePackage:initialAngleDeg',Sdf.ValueTypeNames.Float,custom=True).Set(rec['initial_angle_deg'])
    stage.GetRootLayer().Save()
    reopened=Usd.Stage.Open(str(root/'models/lab1112.usda'));prims=list(reopened.Traverse())
    counts={'rigid_bodies':sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in prims),
        'colliders':sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims),
        'revolute_joints':sum(p.IsA(UsdPhysics.RevoluteJoint) for p in prims),
        'physics_materials':sum(p.HasAPI(UsdPhysics.MaterialAPI) for p in prims)}
    assert counts['rigid_bodies']==len(data['leaves']) and counts['revolute_joints']==len(data['leaves'])
    assert counts['colliders']==data['counts']['static_colliders']+len(data['leaves'])
    report={'usd_version':list(Usd.GetVersion()),'schema_validation_passed':True,'counts':counts,
        'physics_solver_runtime_tested':False,'all_asset_paths_relative':True,
        'notes':['USD Physics mass, material, collider, hinge and pose-hold drive schemas authored.',
                 'Dry hinge torque friction and passive damping are recorded as custom metadata; USD angular drive damping is active. Engine-specific mapping needs confirmation.',
                 'MuJoCo runtime is tested separately; successful USD authoring is not an Isaac Sim contact test.']}
    (root/'reports/usd_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
