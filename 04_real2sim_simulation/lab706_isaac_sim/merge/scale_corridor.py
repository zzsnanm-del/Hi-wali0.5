"""Trial planar layout correction using the candidate door03/05 centre interval.
Preserve Room706 dimensions and standard ordinary-door aperture/leaf sizes.
"""
import json,re
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Vt,UsdUtils
root=Path(__file__).resolve().parents[1];croot=root/'assets/corridor'
original=json.loads((root/'config/merge_alignment.json').read_text());meta=json.loads((croot/'scene.json').read_text());arch=json.loads((croot/'source/architecture.json').read_text());S=meta['scale_m_per_source_unit_provisional']
doors={d['id']:d for d in arch['doors']};centres={k:np.array(d['opening_vertices'])[[0,3]].mean(0)*S for k,d in doors.items()}
anchor=centres['door_03'];pair=centres['door_05'];old_distance=float(np.linalg.norm((pair-anchor)[:2]));wanted=original['second_door']['room_single_double_center_distance_m'];factor=wanted/old_distance
assert .85<factor<1.,factor
def planar(p):
    p=np.array(p,float).copy();p[...,:2]=anchor[:2]+factor*(p[...,:2]-anchor[:2]);return p
wall_maps={}
all_bounds=np.array(meta['bounds_m'])
for wall in arch['walls']:
    candidates=[d for d in arch['doors'] if d.get('wall_id')==wall['id'] and d.get('door_type_hypothesis') in ['single','double']]
    if not candidates:continue
    u=np.r_[wall['tangent_xy'],0.];u/=np.linalg.norm(u)
    corners=np.array([[x,y,0] for x in all_bounds[:,0] for y in all_bounds[:,1]])@u
    ends=[corners.min()-5,corners.max()+5]
    proj_anchor=float(anchor@u);knots=[(v,proj_anchor+factor*(v-proj_anchor)) for v in ends]
    for d in candidates:
        c=centres[d['id']];width=float(np.linalg.norm((np.array(d['opening_vertices'])[0]-np.array(d['opening_vertices'])[3])[:2])*S)
        # Preserve opening, jamb and frame width; shorten only solid intervals between them.
        half=width/2+.07;old=float(c@u);new=float(planar(c)@u)
        knots.extend([(old-half,new-half),(old+half,new+half)])
    knots.sort();x,y=np.array(knots).T;assert np.all(np.diff(x)>0) and np.all(np.diff(y)>0),wall['id']
    wall_maps[wall['id']]=(u,x,y)
def warp(p,wall_id):
    p=np.array(p,float);out=planar(p)
    if wall_id in wall_maps:
        u,x,y=wall_maps[wall_id];t=p@u;target=np.interp(t,x,y);actual=out@u
        out+=(target-actual)[...,None]*u
    return out

base=Usd.Stage.Open(str(root/'scene.usda'));stage=Usd.Stage.CreateNew(str(root/'scene_scaled.usda'))
stage.GetRootLayer().subLayerPaths=['scene.usda'];stage.SetDefaultPrim(stage.GetPrimAtPath('/World'));UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z');UsdPhysics.SetStageKilogramsPerUnit(stage,1.)
cache=UsdGeom.XformCache();static={r['id']:r for r in meta['static']};counts={'scaled_static_meshes':0,'preserved_frame_meshes':0,'moved_leaves':0}
for p in base.Traverse():
    path=str(p.GetPath())
    if not p.IsA(UsdGeom.Mesh) or not path.startswith('/World/Corridor/Architecture/'):continue
    recid=path.split('/')[4];rec=static[recid];m=UsdGeom.Mesh(p);pts=np.array(m.GetPointsAttr().Get(),float)
    W=np.array(cache.GetLocalToWorldTransform(p));world=(np.c_[pts,np.ones(len(pts))]@W)[:,:3]
    door_id=next((d for d in doors if recid.startswith(d+'_')),None)
    if rec['role']=='door_threshold_floor' and recid.removeprefix('floor_threshold_') in doors:door_id=recid.removeprefix('floor_threshold_')
    if rec['role']=='door_fixed' and door_id:
        updated=world+(planar(centres[door_id])-centres[door_id]);counts['preserved_frame_meshes']+=1
    else:
        wall_id=doors[door_id]['wall_id'] if door_id else (re.match(r'wall_\d+',recid).group() if re.match(r'wall_\d+',recid) else None)
        updated=warp(world,wall_id);counts['scaled_static_meshes']+=1
    local=(np.c_[updated,np.ones(len(updated))]@np.linalg.inv(W))[:,:3]
    out=UsdGeom.Mesh(stage.GetPrimAtPath(path));out.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.astype('float32')))
    out.GetExtentAttr().Set(Vt.Vec3fArray([local.min(0).tolist(),local.max(0).tolist()]))
    # Recompute rather than retain normals of oblique faces after changing plan proportions.
    fvc=out.GetFaceVertexCountsAttr().Get();fvi=out.GetFaceVertexIndicesAttr().Get();normals=[];k=0
    for n in fvc:
        f=fvi[k:k+n];k+=n;q=local[f];normal=np.cross(q[1]-q[0],q[2]-q[0]);normal/=max(np.linalg.norm(normal),1e-12);normals.extend([normal.tolist()]*n)
    out.GetNormalsAttr().Set(Vt.Vec3fArray(normals));out.SetNormalsInterpolation('faceVarying')
for leaf in meta['leaves']:
    d=doors[leaf['door_id']];raw=np.array(leaf['authored_hinge_m']);new=warp(raw,d['wall_id'])+np.array(leaf['hinge_mount_offset_m'])
    body=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Corridor/Doors/'+leaf['id']))
    next(op for op in body.GetOrderedXformOps() if op.GetOpType()==UsdGeom.XformOp.TypeTranslate).Set(Gf.Vec3d(*new))
    joint=UsdPhysics.RevoluteJoint(stage.GetPrimAtPath('/World/Corridor/Joints/'+leaf['joint']));joint.GetLocalPos0Attr().Set(Gf.Vec3f(*new));counts['moved_leaves']+=1
T=np.array(original['world_from_room706']);delta=planar(np.array(original['anchor']['room_boundary_placement_m']))-np.array(original['anchor']['room_boundary_placement_m']);T[:3,3]+=delta
room=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Room706'));room.GetOrderedXformOps()[0].Set(Gf.Matrix4d(*T.T.reshape(-1).tolist()))
# Optional registered centre preview follows the same trial XY layout factor.
M=np.eye(4);M[0,0]=M[1,1]=factor;M[:2,3]=(1-factor)*anchor[:2]
ref=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Corridor/Reference3DGS'));ref.AddTransformOp().Set(Gf.Matrix4d(*M.T.reshape(-1).tolist()))
stage.GetRootLayer().customLayerData={'status':'candidate planar correction based on door03/05 pair','planar_layout_factor':factor,'door_widths_preserved':True,'room_scale':1.0,'height_changed':False}
stage.GetRootLayer().Save()

report=dict(original);report['status']='Trial: corridor XY layout correction, candidate door03/05 correspondence; not a new survey'
report['world_from_room706']=T.tolist();report['room_footprint_world_xy_m']=(np.array(original['room_footprint_world_xy_m'])+delta[:2]).tolist()
report['anchor']=dict(original['anchor']);report['anchor']['room_boundary_placement_m']=(T[:3,:3]@np.array(original['anchor']['source_center_m'])+T[:3,3]).tolist();report['anchor']['shared_wall_room_surface_offset_m']*=factor
report['corridor_planar_layout_factor']=factor;report['corridor_planar_reduction_percent']=(1-factor)*100;report['room_scale_factor']=1.
pred=np.array(original['second_door']['transformed_room_double_center_m'])+delta;u=np.array(T[:3,0]);new_pair=planar(pair)
report['second_door']={'confirmed':False,'trial_correspondence':'door_05','transformed_room_double_center_m':pred.tolist(),'original_corridor_pair_distance_m':old_distance,'corrected_corridor_pair_distance_m':float(np.linalg.norm((new_pair-anchor)[:2])),'room_single_double_center_distance_m':wanted,'remaining_along_wall_error_m':float((pred-new_pair)@u)}
report['geometry_changes']=counts;report['door_clear_widths_m']={'single':.975,'double':1.68};report['height_changed']=False
report['limits_of_inference']='One candidate door-pair interval constrains this trial factor; it does not establish a uniform metric error across the corridor. Existing surveyed branch/column sizes are also changed by the plan-layout trial and need reconciliation before release.'
report['limitations']=['Candidate door03/05 correspondence constrains this trial only.','Room706 dimensions and furniture unchanged.','Corridor XY layout uses a trial factor with ordinary door widths preserved.','Previously surveyed branch and column dimensions require reconciliation before a release.','Door height differences remain unresolved.']
report['original_corridor_bounds_xy_span_m']=(np.array(meta['bounds_m'])[1,:2]-np.array(meta['bounds_m'])[0,:2]).tolist();report['scaled_corridor_bounds_xy_span_m']=(np.array(report['original_corridor_bounds_xy_span_m'])*factor).tolist()
(root/'config/merge_alignment_scaled.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))

meshes=[];cache=UsdGeom.XformCache()
for p in stage.Traverse():
    if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility()=='invisible':continue
    m=UsdGeom.Mesh(p);pts=np.array(m.GetPointsAttr().Get(),float)
    if not len(pts):continue
    W=np.array(cache.GetLocalToWorldTransform(p));pts=(np.c_[pts,np.ones(len(pts))]@W)[:,:3]
    fvc=m.GetFaceVertexCountsAttr().Get();fvi=m.GetFaceVertexIndicesAttr().Get();faces=[];k=0
    for n in fvc:
        f=fvi[k:k+n];k+=n
        for j in range(1,n-1):faces.append([int(f[0]),int(f[j]),int(f[j+1])])
    col=m.GetDisplayColorAttr().Get();color=list(col[0]) if col else [.55,.6,.65];mat,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
    if mat:
        shader,*_=mat.ComputeSurfaceSource()
        if shader:
            value=shader.GetInput('diffuseColor').Get()
            if value is not None:color=list(value)
    role='room_furniture' if str(p.GetPath()).startswith('/World/Room706') else 'corridor'
    if '/_706_Room_Walls/' in str(p.GetPath()):role='room_wall'
    if '/Floor_Main/' in str(p.GetPath()):role='room_floor'
    meshes.append({'path':str(p.GetPath()),'vertices':pts.tolist(),'faces':faces,'color':color,'role':role})
(root/'assets/visible_meshes_scaled.json').write_text(json.dumps(meshes,separators=(',',':')))
_,_,missing=UsdUtils.ComputeAllDependencies(str(root/'scene_scaled.usda'));assert not missing,list(map(str,missing))
print(json.dumps(report,ensure_ascii=False),flush=True)
