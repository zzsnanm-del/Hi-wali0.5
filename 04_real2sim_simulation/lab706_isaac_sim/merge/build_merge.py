"""Compose unchanged sources, register Room706 on corridor door03, author overrides.
Requires the server's existing USD and NumPy runtimes; no model inference.
"""
import json,math,hashlib
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Vt,UsdUtils

root=Path(__file__).resolve().parents[1]
croot=root/'assets/corridor';rroot=root/'assets/room706'
(root/'reports').mkdir(exist_ok=True);(root/'config').mkdir(exist_ok=True)
architecture=json.loads((croot/'source/architecture.json').read_text())
meta=json.loads((croot/'scene.json').read_text());scale=meta['scale_m_per_source_unit_provisional']
doors=json.loads((rroot/'config/doors.json').read_text())['openings']
room_single=next(d for d in doors if d['kind']=='single');room_double=next(d for d in doors if d['kind']=='double')
def opening(d):return np.array(d['opening_vertices'],float)*scale
target=next(d for d in architecture['doors'] if d['id']=='door_03')
v=opening(target);anchor=v[[0,3]].mean(0)
u=v[0]-v[3];u[2]=0;u/=np.linalg.norm(u)
leaf=next(v for v in meta['leaves'] if v['door_id']=='door_03')
out=np.array(leaf['hinge_mount_offset_m']);out[2]=0;out/=np.linalg.norm(out)
# Room interior is negative source Y. Rotate only about gravity, with no scale.
ey=-out;ex=np.array([ey[1],-ey[0],0.]);R=np.column_stack([ex,ey,[0,0,1.]])
assert np.linalg.det(R)>.999999
source=np.array([(room_single['x_min_m']+room_single['x_max_m'])/2,room_single['wall_inner_y_m'],0.])
# Place the room's inner wall boundary at the corridor's room-facing surface.
# Measure that offset from actual nearby collision/visual vertices, not a guessed thickness.
offsets=[]
for rec in meta['static']:
    if not rec['id'].startswith('wall_02_piece_') or abs(rec['position_m'][1]-anchor[1])>1.2:continue
    vv=np.array([list(map(float,l.split()[1:4])) for l in (croot/rec['visual_mesh']).read_text().splitlines() if l.startswith('v ')])+rec['position_m']
    offsets.append(float(((vv-anchor)@out).max()))
wall_offset=max(offsets);assert 0<wall_offset<.3,wall_offset
t=anchor+out*wall_offset-R@source
T=np.eye(4);T[:3,:3]=R;T[:3,3]=t

stage=Usd.Stage.CreateNew(str(root/'scene.usda'))
w=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(w.GetPrim())
UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z');UsdPhysics.SetStageKilogramsPerUnit(stage,1.)
c=UsdGeom.Xform.Define(stage,'/World/Corridor');c.GetPrim().GetReferences().AddReference('assets/corridor/scene.usda','/World')
room=UsdGeom.Xform.Define(stage,'/World/Room706')
room.AddTransformOp().Set(Gf.Matrix4d(*T.T.reshape(-1).tolist()))
asset=stage.DefinePrim('/World/Room706/Asset','Xform');asset.GetReferences().AddReference('assets/room706/scene.usdc','/root')
stage.OverridePrim('/World/Room706/Asset/Doors').SetActive(False)
stage.OverridePrim('/World/Corridor/OverviewCamera').SetActive(False)

# Only the shared facade is removed in this composition. The source mesh stays untouched.
source_stage=Usd.Stage.Open(str(rroot/'scene.usdc'));cache=UsdGeom.XformCache()
# The 706 release keeps physics materials and two visual materials outside /root.
# Reference them explicitly and retarget bindings so composition preserves friction/appearance.
for name in ['PhysicsMaterials','PackageLooks']:
    stage.DefinePrim('/World/Room706/'+name).GetReferences().AddReference('assets/room706/scene.usdc','/'+name)
rebound=0
for p in Usd.PrimRange(source_stage.GetDefaultPrim()):
    dst='/World/Room706/Asset'+str(p.GetPath())[len('/root'):]
    target_prim=stage.GetPrimAtPath(dst)
    if not target_prim or not target_prim.IsActive():continue
    for rel in p.GetRelationships():
        targets=rel.GetTargets()
        if not any(str(v).startswith(('/PhysicsMaterials','/PackageLooks')) for v in targets):continue
        mapped=[]
        for value in targets:
            value=str(value)
            mapped.append('/World/Room706/Asset'+value[len('/root'):] if value.startswith('/root') else '/World/Room706'+value)
        target_prim.CreateRelationship(rel.GetName()).SetTargets(mapped);rebound+=1
stage.OverridePrim('/World/Room706/Asset/env_light').SetActive(False)
wall_path='/root/_706_Room_Walls/MetricSurvey_wall_001';sm=UsdGeom.Mesh(source_stage.GetPrimAtPath(wall_path))
points=np.array(sm.GetPointsAttr().Get());matrix=np.array(cache.GetLocalToWorldTransform(sm.GetPrim()))
world=np.c_[points,np.ones(len(points))]@matrix;world=world[:,:3]
counts=np.array(sm.GetFaceVertexCountsAttr().Get());indices=np.array(sm.GetFaceVertexIndicesAttr().Get())
new_counts=[];new_indices=[];new_normals=[];removed=[];k=0
boundary=room_single['wall_inner_y_m']
for i,n in enumerate(counts):
    face=indices[k:k+n];k+=n
    if np.min(world[face,1])>=boundary-.0001:
        removed.append(i);continue
    new_counts.append(int(n));new_indices.extend(map(int,face))
    q=points[face];normal=np.cross(q[1]-q[0],q[2]-q[0]);normal/=max(np.linalg.norm(normal),1e-12)
    new_normals.extend([normal.tolist()]*int(n))
assert removed and len(new_counts)>50,(len(removed),len(new_counts))
mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/World/Room706/Asset/_706_Room_Walls/MetricSurvey_wall_001'))
mesh.GetFaceVertexCountsAttr().Set(new_counts);mesh.GetFaceVertexIndicesAttr().Set(new_indices)
mesh.GetNormalsAttr().Set(Vt.Vec3fArray(new_normals));mesh.SetNormalsInterpolation('faceVarying')
# Remaining room walls are a static concave triangle mesh. Never convex-hull the whole room.
UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('none')
stage.GetRootLayer().customLayerData={'status':'trial merge on door03; second-door correspondence pending','room_scale_changed':False}
fp_local=np.array(json.loads((rroot/'config/dimensions.json').read_text())['room_footprint_stored_xy_m'])
preview_target=(np.c_[fp_local,np.zeros(len(fp_local))]@R.T+t).mean(0)+[0,0,1]
camera=UsdGeom.Camera.Define(stage,'/World/PreviewCamera')
camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(preview_target+[13,-11,16])),Gf.Vec3d(*preview_target),Gf.Vec3d(0,0,1)).GetInverse())
camera.CreateFocalLengthAttr(24);camera.CreateClippingRangeAttr(Gf.Vec2f(.03,1000))
stage.GetRootLayer().Save()

room_double_center=np.array([(room_double['x_min_m']+room_double['x_max_m'])/2,room_double['wall_inner_y_m'],0.])
pred=R@room_double_center+t
candidates=[]
for d in architecture['doors']:
    if d.get('wall_id')!=target.get('wall_id') or d.get('door_type_hypothesis')!='double':continue
    center=opening(d)[[0,3]].mean(0)
    along=float(np.dot(pred-center,u));candidates.append({'id':d['id'],'center_m':center.tolist(),'along_wall_error_m':along,'abs_error_m':abs(along)})
candidates.sort(key=lambda v:v['abs_error_m'])
footprint=np.array(json.loads((rroot/'config/dimensions.json').read_text())['room_footprint_stored_xy_m'])
fp=np.c_[footprint,np.zeros(len(footprint))]@R.T+t
report={'status':'trial: anchored only to door03 per user instruction','units':'m','room_scale_factor':1.,'rotation_about_z_deg':float(np.rad2deg(np.arctan2(R[1,0],R[0,0]))),'world_from_room706':T.tolist(),
    'anchor':{'corridor_door':'door_03','room_door':'SINGLE','source_center_m':source.tolist(),'corridor_opening_center_m':anchor.tolist(),'room_boundary_placement_m':(R@source+t).tolist(),'shared_wall_room_surface_offset_m':wall_offset,'widths_m':[room_single['clear_width_m'],float(np.linalg.norm(v[0,:2]-v[3,:2]))]},
    'shared_facade':{'removed_faces_in_composition':len(removed),'retained_faces':len(new_counts),'source_asset_modified':False,'room_door_models_deactivated':True,'corridor_door_models_retained':True},
    'second_door':{'transformed_room_double_center_m':pred.tolist(),'room_single_double_center_distance_m':float(np.linalg.norm(source-room_double_center)),'candidates':candidates,'confirmed':False},
    'door_height_difference':{'room_estimate_m':room_single['height_m'],'corridor_estimate_m':float(v[:,2].max()),'difference_m':float(v[:,2].max()-room_single['height_m']),'resolution':'Keep corridor opening and leaf for this trial; no silent vertical rescale.'},
    'room_footprint_world_xy_m':fp[:,:2].tolist(),'room_extent_local_xy_m':np.ptp(footprint,axis=0).tolist(),
    'sources':{'room706_sha256':hashlib.sha256((rroot/'scene.usdc').read_bytes()).hexdigest(),'corridor_sha256':hashlib.sha256((croot/'scene.usda').read_bytes()).hexdigest()},
    'limitations':['Second door is a geometric check, not a confirmed correspondence.','No roof, scale, furniture positions or surveyed room dimensions were changed.','Shared wall removal and retained corridor door height are trial composition overrides.','Room706 Gaussian data was not added; corridor Gaussian reference remains available.']}
(root/'config/merge_alignment.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))

# Export visible USD meshes for lightweight Viser inspection. Collision meshes remain in USD.
cache=UsdGeom.XformCache();meshes=[]
for p in stage.Traverse():
    if not p.IsA(UsdGeom.Mesh):continue
    m=UsdGeom.Mesh(p)
    if UsdGeom.Imageable(p).ComputeVisibility()=='invisible':continue
    pts=np.array(m.GetPointsAttr().Get(),float)
    if not len(pts):continue
    W=np.array(cache.GetLocalToWorldTransform(p));pts=(np.c_[pts,np.ones(len(pts))]@W)[:,:3]
    fvc=m.GetFaceVertexCountsAttr().Get();fvi=m.GetFaceVertexIndicesAttr().Get();faces=[];k=0
    for n in fvc:
        f=fvi[k:k+n];k+=n
        for j in range(1,n-1):faces.append([int(f[0]),int(f[j]),int(f[j+1])])
    color=[.55,.60,.65];color_attr=m.GetDisplayColorAttr().Get()
    if color_attr:color=list(color_attr[0])
    material,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
    if material:
        shader,*_=material.ComputeSurfaceSource()
        if shader:
            value=shader.GetInput('diffuseColor').Get()
            if value is not None:color=list(value)
    role='room_furniture' if str(p.GetPath()).startswith('/World/Room706') else 'corridor'
    if '/_706_Room_Walls/' in str(p.GetPath()):role='room_wall'
    if '/Floor_Main/' in str(p.GetPath()):role='room_floor'
    meshes.append({'path':str(p.GetPath()),'vertices':pts.tolist(),'faces':faces,'color':color,'role':role})
(root/'assets/visible_meshes.json').write_text(json.dumps(meshes,separators=(',',':')))
layers,assets,missing=UsdUtils.ComputeAllDependencies(str(root/'scene.usda'));assert not missing,list(map(str,missing))
(root/'reports/composition.json').write_text(json.dumps({'passed':True,'visible_meshes':len(meshes),'retargeted_material_bindings':rebound,'physics_scenes':[str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)],'rigid_bodies':sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse()),'revolute_joints':sum(p.IsA(UsdPhysics.RevoluteJoint) for p in stage.Traverse()),'missing_assets':list(map(str,missing))},indent=2))
print(json.dumps(report,ensure_ascii=False),flush=True)
