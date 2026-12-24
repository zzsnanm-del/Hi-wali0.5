"""Read-only USD import into a private MuJoCo scene, retaining the tested Go2.

Visual meshes and colors come from the USD; collision metadata determines
static/dynamic behavior. Inventory labels are never supplied to DualMap.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdShade
from scipy.spatial.transform import Rotation


def numbers(v):return ' '.join(f'{float(x):.10g}' for x in np.asarray(v).ravel())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--robot-scene',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True);(out/'meshes').mkdir(exist_ok=True)
    before={str(p.relative_to(args.source)):sha(p) for p in args.source.rglob('*') if p.is_file()}
    stage=Usd.Stage.Open(str(args.source/'scene.usdc'))
    components=json.loads((args.source/'config/components.json').read_text())['components']
    bypath={x['prim_path']:x for x in components}
    objects=json.loads((args.source/'config/objects.json').read_text())['objects']
    initial=json.loads((args.source/'config/initial_state.json').read_text())['objects']
    dynamic={x['id']:x for x in initial};masses={x['id']:x['mass_kg'] for x in objects if x['motion']=='dynamic'}
    previous=ET.parse(args.robot_scene/'scene.xml').getroot()
    root=ET.Element('mujoco',model='room706_official_go2')
    for tag in ('compiler','option','default'):
        root.append(copy.deepcopy(previous.find(tag)))
    root.find('compiler').set('meshdir','.')
    asset=ET.SubElement(root,'asset');world=ET.SubElement(root,'worldbody')
    ET.SubElement(root,'visual');vis=root.find('visual')
    ET.SubElement(vis,'global',offwidth='960',offheight='544')
    ET.SubElement(vis,'headlight',ambient='.45 .45 .45',diffuse='.65 .65 .65',specular='.1 .1 .1')
    ET.SubElement(vis,'map',znear='.02',zfar='30')
    ET.SubElement(vis,'rgba',haze='.1 .1 .12 1')
    ET.SubElement(world,'light',pos='0 0 5',dir='0 0 -1',directional='true',diffuse='.7 .7 .7',ambient='.35 .35 .35')
    robot=copy.deepcopy(previous.find('worldbody/body[@name="base_link"]'))
    robot.set('pos','0.5 0 0.32');robot.set('quat','1 0 0 0')
    robot_names={b.get('name') for b in robot.iter('body')}
    used_mesh={g.get('mesh') for g in robot.iter('geom') if g.get('mesh')}
    used_material={g.get('material') for g in robot.iter('geom') if g.get('material')}
    for a in previous.find('asset'):
        if a.tag=='mesh' and a.get('name') in used_mesh or a.tag=='material' and a.get('name') in used_material:
            item=copy.deepcopy(a)
            if item.get('file'):item.set('file',str((args.robot_scene/item.get('file')).resolve()))
            asset.append(item)
    world.append(robot)
    contact=ET.SubElement(root,'contact')
    for e in previous.find('contact'):
        if e.get('body1') in robot_names and e.get('body2') in robot_names:contact.append(copy.deepcopy(e))
    for tag in ('actuator','sensor'):root.append(copy.deepcopy(previous.find(tag)))
    manifest=json.loads((args.robot_scene/'manifest.json').read_text())
    optical=np.array(manifest['robot']['camera_optical_rotation_base'])
    quat=Rotation.from_matrix(optical@np.diag([1.,-1.,-1.])).as_quat()
    fovy=np.degrees(2*np.arctan(272/480))
    ET.SubElement(robot,'camera',name='robot_rgbd',pos=numbers(manifest['robot']['camera_position_base']),quat=numbers(quat[[3,0,1,2]]),fovy=str(fovy))
    bodies={};rigids=[]
    for name,item in dynamic.items():
        body=ET.SubElement(world,'body',name=name,pos=numbers(item['position_m']),quat=numbers(item['orientation_wxyz']))
        ET.SubElement(body,'freejoint',name=name+'_free');bodies[name]=body
        rigids.append(dict(handle=name,body=name,dynamic=True))
    materials={};records=[];colliders=0;split_colliders=0
    for index,prim in enumerate(p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)):
        mesh=UsdGeom.Mesh(prim);meta=bypath[str(prim.GetPath())]
        pts=np.array(mesh.GetPointsAttr().Get(),dtype=float)
        transform=np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        vertices=(np.column_stack([pts,np.ones(len(pts))])@transform)[:,:3]
        counts=np.array(mesh.GetFaceVertexCountsAttr().Get());ids=np.array(mesh.GetFaceVertexIndicesAttr().Get())
        faces=[];offset=0
        for n in counts:
            f=ids[offset:offset+n];offset+=n
            faces.extend([[f[0],f[j],f[j+1]] for j in range(1,n-1)])
        faces=np.array(faces,dtype=int)
        if np.linalg.det(transform[:3,:3])<0:faces=faces[:,::-1]
        if mesh.GetOrientationAttr().Get()=='leftHanded':faces=faces[:,::-1]
        rgba=[.6,.6,.6,1.];roughness=.6;metallic=0.
        mat=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if mat:
            for shader in Usd.PrimRange(mat.GetPrim()):
                color=shader.GetAttribute('inputs:diffuseColor').Get()
                if color is not None:
                    rgba[:3]=list(color)
                    value=shader.GetAttribute('inputs:opacity').Get()
                    if value is not None:rgba[3]=float(value)
                    value=shader.GetAttribute('inputs:roughness').Get()
                    if value is not None:roughness=float(value)
                    value=shader.GetAttribute('inputs:metallic').Get()
                    if value is not None:metallic=float(value)
        # Preserve authored tint; nearly transparent glass stays visible and depth-valid.
        key=tuple(rgba+[roughness,metallic])
        if key not in materials:
            name='usd_material_'+str(len(materials));materials[key]=name
            ET.SubElement(asset,'material',name=name,rgba=numbers(rgba),shininess=str(1-roughness),specular=str(.15+.35*metallic))
        body=world;local=vertices.copy()
        if meta['object_id'] in dynamic:
            item=dynamic[meta['object_id']];body=bodies[item['id']]
            rot=Rotation.from_quat(np.array(item['orientation_wxyz'])[[1,2,3,0]]).as_matrix()
            local=(vertices-np.array(item['position_m']))@rot
        name=f'usd_mesh_{index:04d}';path=out/'meshes'/f'{name}.obj'
        tri=trimesh.Trimesh(local,faces,process=False)
        if len(local)<4 or np.linalg.matrix_rank(local-local.mean(axis=0),tol=1e-7)<3:
            # MuJoCo mesh assets need a nonzero 3D hull. Keep the original
            # front face and add a 0.1 mm backing only to planar visuals.
            n=tri.face_normals[0];nv=len(local)
            padded=np.vstack([local,local-n*.0001])
            padded_faces=np.vstack([faces,faces[:,::-1]+nv])
            edges=tri.edges_sorted
            unique,count=np.unique(edges,axis=0,return_counts=True)
            side=[]
            for a,b in unique[count==1]:side.extend([[a,b,b+nv],[a,b+nv,a+nv]])
            if side:padded_faces=np.vstack([padded_faces,side])
            visual=trimesh.Trimesh(padded,padded_faces,process=False)
        else:visual=tri
        visual.export(path)
        ET.SubElement(asset,'mesh',name=name,file='meshes/'+path.name)
        ET.SubElement(body,'geom',name=name+'_visual',type='mesh',mesh=name,material=materials[key],contype='0',conaffinity='0',group='2',density='0')
        parts=[]
        if meta['collision_enabled']:
            # Authored walls/floor are compound disconnected solids. A single
            # convex hull would fill the room or close door openings.
            if meta['collision_approximation'] in (None,'none'):
                clean=trimesh.Trimesh(local,faces,process=True)
                parts=[]
                for piece in clean.split(only_watertight=False):
                    if piece.is_convex:
                        parts.append(piece)
                    else:
                        # Preserve concave wall openings using surface prisms,
                        # rather than a hull spanning the complete room.
                        for triangle,normal in zip(piece.triangles,piece.face_normals):
                            if np.linalg.norm(np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0]))<1e-10:continue
                            v=np.vstack([triangle+normal*.001,triangle-normal*.001])
                            parts.append(trimesh.Trimesh(v,[[0,1,2],[5,4,3],[0,3,4],[0,4,1],[1,4,5],[1,5,2],[2,5,3],[2,3,0]],process=False))
            else:parts=[tri]
            split_colliders+=max(0,len(parts)-1)
            for part_idx,part in enumerate(parts):
                collision_name=name+f'_collision_{part_idx}'
                if np.min(part.extents)<1e-5:
                    # Keep a 2 mm backing for a genuinely planar source surface.
                    size=np.maximum(part.extents/2,.001)
                    attrib=dict(type='box',pos=numbers(part.bounds.mean(axis=0)),size=numbers(size))
                else:
                    coll_path=out/'meshes'/f'{collision_name}.obj';part.export(coll_path)
                    ET.SubElement(asset,'mesh',name=collision_name,file='meshes/'+coll_path.name)
                    attrib=dict(type='mesh',mesh=collision_name)
                friction='.65 .005 .0001' if meta['category']=='floor' else '.45 .005 .0001'
                if meta['object_id'] in dynamic:friction='.50 .005 .0001'
                geom=ET.SubElement(body,'geom',name=collision_name,**attrib,friction=friction,rgba='0.4 0.5 0.6 0.15',group='3',contype='1',conaffinity='1')
                if meta['object_id'] in dynamic:geom.set('mass',str(masses[meta['object_id']]))
                colliders+=1
        records.append(dict(prim=str(prim.GetPath()),vertices=len(local),triangles=len(faces),bounds=np.column_stack([vertices.min(axis=0),vertices.max(axis=0)]).tolist(),colliders=len(parts)))
    ET.indent(root);ET.ElementTree(root).write(out/'scene.xml',encoding='unicode')
    data=dict(scene='706 room v1.0.0',scene_id='room706_v1',physics_authority=manifest['physics_authority'],frame='metric Z-up',rigid=rigids,articulated=[],robot=manifest['robot'],source_usd=str(args.source/'scene.usdc'),source_scene_sha256=before['scene.usdc'],source_snapshot_sha256=before['scene.usdc'],scene_xml_sha256=sha(out/'scene.xml'),source_gs_used_for_camera=False,source_semantic_inventory_used_by_mapper=False,limitations=['Private geometry conversion, not the native Isaac/PhysX runtime.','USD solid mesh hulls preserve convex furniture; disconnected wall solids split to retain openings.','PBR colors retained; MuJoCo rasterizer differs from Isaac RTX.','MuJoCo friction is an approximation to the USD static/dynamic material pairs.'])
    (out/'manifest.json').write_text(json.dumps(data,indent=2))
    after={str(p.relative_to(args.source)):sha(p) for p in args.source.rglob('*') if p.is_file()}
    assert before==after
    report=dict(source_files_unchanged=True,source_files=len(before),mesh_count=len(records),logical_objects=len(objects),dynamic_bodies=len(dynamic),collision_geoms=colliders,extra_compound_collision_parts=split_colliders,meshes=records)
    (out/'conversion-report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='meshes'}))


if __name__=='__main__':main()
