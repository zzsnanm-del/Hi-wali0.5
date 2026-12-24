"""走廊（lab1112）物理仿真场景与 29 片铰链门扇几何构建脚本。

核心职责：
  读取人工复核后的建筑结构网格与 SAM3D 门实例清单，构建视觉外观（group=2，无碰撞）与
  物理碰撞（group=3，凹地板按三角面拆分为凸包）分离的 MuJoCo MJCF / OpenUSD 便携场景包，
  输出包含文件 SHA-256 与门扇初始状态的 manifest。
"""
import argparse, hashlib, json, math, shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

def numbers(v): return ' '.join(f'{float(x):.12g}' for x in np.asarray(v).ravel())
def quat(R):
    q=Rotation.from_matrix(R).as_quat();return np.r_[q[3],q[:3]]
def world_meshes(scene):
    for node in scene.graph.nodes_geometry:
        tf,key=scene.graph[node];g=scene.geometry[key].copy();g.apply_transform(tf)
        yield key,g
def write_json(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--architecture',type=Path,required=True)
    ap.add_argument('--architecture-json',type=Path,required=True);ap.add_argument('--doors',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();root=a.output.resolve()
    for d in ['assets/meshes','assets/visual','assets/collision','assets/usd','models','source','reports']:(root/d).mkdir(parents=True,exist_ok=True)
    cfg=json.loads((root/'config/physics.json').read_text());meta=json.loads(a.architecture_json.read_text())
    door_meta=json.loads((a.doors/'assembly/door_instances.json').read_text());roles={v['id']:v['role'] for v in meta['components']}
    components={v['id']:v for v in meta['components']}
    xml=ET.Element('mujoco',model='lab1112_physics_scene')
    ET.SubElement(xml,'compiler',angle='radian',meshdir='../assets/meshes',inertiafromgeom='false',fusestatic='false')
    ET.SubElement(xml,'option',timestep=str(cfg['timestep_s']),gravity=numbers(cfg['gravity_m_s2']),integrator='implicitfast',iterations='80',tolerance='1e-9')
    ET.SubElement(xml,'statistic',center='-1.3 11.2 1.4',extent='28')
    default=ET.SubElement(xml,'default');ET.SubElement(default,'geom',condim='3',solref='0.015 1',solimp='0.95 0.99 0.001',margin='0.001')
    visual=ET.SubElement(xml,'visual');ET.SubElement(visual,'headlight',ambient='.45 .45 .45',diffuse='.7 .7 .7')
    asset=ET.SubElement(xml,'asset');world=ET.SubElement(xml,'worldbody')
    ET.SubElement(world,'light',pos='0 10 12',dir='0 0 -1',directional='true')
    manifest={'schema_version':1,'name':'lab1112_physics_scene','units':cfg['units'],
        'engine_primary':'MuJoCo 3.5.0','physics_config':'config/physics.json',
        'entrypoints':{'mjcf':'models/lab1112.xml','usd':'models/lab1112.usda','visual_glb':'assets/visual/lab1112_initial.glb'},
        'scale_m_per_source_unit_provisional':door_meta['scale_m_per_source_unit_provisional'],
        'metric_scale_independently_validated':False,'static':[],'leaves':[],
        'door_initial_states':door_meta['records'],'floor_test_points':[],
        'limits':['Unobserved central rooms and stair flights are not built; floor remains absent there.',
                  'Door physical parameters, frame-side hinge mounts and one-way limits are configurable engineering assumptions.',
                  'USD and MJCF preserve units and assets; cross-engine contact solvers can differ.']}
    mesh_cache={};visual_snapshot=trimesh.Scene()
    def mesh_asset(name,g):
        rel=f'assets/meshes/{name}.obj';g.export(root/rel,include_color=True)
        ET.SubElement(asset,'mesh',name=name,file=name+'.obj')
        mesh_cache[name]=rel;return name
    def friction(mat):
        v=cfg['materials'][mat];return numbers([v['dynamic_friction'],v['torsional_friction'],v['rolling_friction']])
    def add_static(ident,g,role,component=None):
        visual_snapshot.add_geometry(g.copy(),geom_name=ident,node_name=ident)
        center=g.bounds.mean(0);local=g.copy();local.apply_translation(-center)
        visname=mesh_asset('visual_'+ident,local)
        mat='floor' if role in ['floor','door_threshold_floor'] else 'glass' if role=='glazing_panel' else 'metal' if role.startswith('door_') or role=='closed_elevator_panel' else 'wall'
        rgba=[.55,.56,.57,1] if mat=='floor' else [.43,.68,.74,.22] if mat=='glass' else [.38,.41,.44,1] if mat=='metal' else [.59,.69,.75,1]
        if role=='door_fixed' and g.visual.kind=='vertex':rgba=(g.visual.vertex_colors.mean(0)/255).tolist()
        ET.SubElement(world,'geom',name='vis_'+ident,type='mesh',mesh=visname,pos=numbers(center),rgba=numbers(rgba),group='2',contype='0',conaffinity='0',density='0')
        # MuJoCo mesh contacts use convex hulls: split the concave lobby slab.
        collision_parts=[]
        if local.is_convex:collision_parts=[local]
        elif role in ['floor','door_threshold_floor']:
            top=local.bounds[1,2];bottom=local.bounds[0,2]
            for tri in local.triangles:
                if np.max(abs(tri[:,2]-top))<1e-5:
                    pts=np.r_[tri,np.c_[tri[:,:2],np.full(3,bottom)]]
                    collision_parts.append(trimesh.convex.convex_hull(pts))
        else:raise ValueError(f'Unreviewed nonconvex architectural part: {ident}')
        rec={'id':ident,'role':role,'material':mat,'position_m':center.tolist(),'visual_mesh':mesh_cache[visname],
             'rgba':rgba,'collisions':[],'normal':component.get('normal') if component else None}
        for j,part in enumerate(collision_parts):
            name=visname if len(collision_parts)==1 and local.is_convex else mesh_asset(f'collision_{ident}_{j}',part)
            cname=f'col_{ident}_{j}'
            ET.SubElement(world,'geom',name=cname,type='mesh',mesh=name,pos=numbers(center),group='3',rgba='0.2 0.8 0.3 0',friction=friction(mat),density='0')
            rec['collisions'].append({'geom':cname,'mesh':mesh_cache[name],'convex':True})
        manifest['static'].append(rec)
        if role=='floor':
            tris=g.triangles;top=g.bounds[1,2];inds=np.where(np.max(abs(tris[:,:,2]-top),axis=1)<1e-5)[0]
            tri=tris[inds[np.argmax(g.area_faces[inds])]]
            manifest['floor_test_points'].append({'id':ident,'point_m':tri.mean(0).tolist()})
    base=trimesh.load(a.architecture,force='scene')
    for name,g in world_meshes(base):add_static(name,g,roles[name],components[name])
    assembly=trimesh.load(a.doors/'assembly/doors_initial_state.glb',force='scene')
    baked_door_meshes=dict(world_meshes(assembly))
    for spec in door_meta['render_nodes']:
        if spec['kind']=='static':add_static(spec['id'],baked_door_meshes[spec['mesh']],'door_fixed')
    variants={};qinit=[];collision_snapshot=[]
    for spec in door_meta['render_nodes']:
        if spec['kind']!='leaf':continue
        ident=spec['id'];width=spec['width_m'];thickness=spec['thickness_m_assumed']
        axis=np.array(spec['vertical_axis_per_z']);height=spec['height_m']*np.linalg.norm(axis);z=axis/np.linalg.norm(axis)
        u=np.array(spec['closed_u']);n=np.array(spec['normal_toward_walkway']);n-=z*np.dot(n,z);n/=np.linalg.norm(n)
        y=np.cross(z,u);y/=np.linalg.norm(y);Rclosed=np.c_[u,y,z];sign=1 if np.dot(y,n)>0 else -1
        angle=math.radians(spec['initial_angle_deg']);Rinitial=Rclosed@Rotation.from_rotvec([0,0,sign*angle]).as_matrix()
        opening_sign=1 if angle>1e-8 else -1 if angle<-1e-8 else cfg['door']['default_opening_sign_for_closed_doors']
        mount_depth=cfg['door']['frame_depth_m']/2+thickness/2+cfg['door']['hinge_mount_clearance_m']
        hinge=np.array(spec['hinge_m'])+n*opening_sign*mount_depth
        limits_deg=[0.,cfg['door']['limit_deg'][1]] if opening_sign>0 else [cfg['door']['limit_deg'][0],0.]
        variant=Path(spec['template']).stem+('_mirror_y' if sign<0 else '')
        if variant not in variants:
            g=trimesh.load(a.doors/'assembly'/spec['template'],force='mesh')
            if sign<0:g.vertices[:,1]*=-1;g.faces=g.faces[:,::-1]
            glb=f'assets/visual/{variant}.glb';g.export(root/glb)
            variants[variant]={'mesh':g,'glb':glb,'obj':f'assets/meshes/template_{variant}.obj'}
            g.export(root/variants[variant]['obj'],include_color=True)
        g=variants[variant]['mesh'].copy();g.vertices*=np.array([width,thickness,height]);vname=mesh_asset('visual_'+ident,g)
        body=ET.SubElement(world,'body',name=ident,pos=numbers(hinge),quat=numbers(quat(Rinitial)))
        mass=cfg['door']['areal_density_kg_m2']*width*height
        inertia=mass/12*np.array([thickness**2+height**2,width**2+height**2,width**2+thickness**2])
        ET.SubElement(body,'inertial',pos=numbers([width/2,0,height/2]),mass=f'{mass:.9g}',diaginertia=numbers(inertia))
        joint=ident+'_hinge';limits=np.deg2rad(limits_deg)
        ET.SubElement(body,'joint',name=joint,type='hinge',axis=numbers([0,0,sign]),ref=f'{angle:.12g}',limited='true',range=numbers(limits),
            damping=str(cfg['door']['hinge_damping_Nm_s_rad']),frictionloss=str(cfg['door']['hinge_frictionloss_Nm']),armature=str(cfg['door']['hinge_armature_kg_m2']))
        ET.SubElement(body,'geom',name='vis_'+ident,type='mesh',mesh=vname,group='2',rgba='.4 .42 .44 1',contype='0',conaffinity='0',density='0')
        ET.SubElement(body,'geom',name='col_'+ident,type='box',pos=numbers([width/2,0,height/2]),size=numbers([width/2,thickness/2,height/2]),group='3',rgba='.9 .4 .1 0',friction=friction('metal'),density='0')
        manifest['leaves'].append({'id':ident,'door_id':spec['door_id'],'body':ident,'joint':joint,'collider':'col_'+ident,
            'position_m':hinge.tolist(),'authored_hinge_m':spec['hinge_m'],'hinge_mount_offset_m':(hinge-np.array(spec['hinge_m'])).tolist(),
            'hinge_mount_basis':'estimated frame-side mounting clearance; shifts leaf depth to avoid jamb self-penetration; not a field measurement',
            'limit_deg':limits_deg,'initial_quat_wxyz':quat(Rinitial).tolist(),'closed_quat_wxyz':quat(Rclosed).tolist(),
            'axis_sign':sign,'initial_angle_deg':spec['initial_angle_deg'],'mass_kg':mass,'diagonal_inertia_kg_m2':inertia.tolist(),
            'center_of_mass_m':[width/2,0,height/2],'size_m':[width,thickness,height],
            'visual_glb':variants[variant]['glb'],'template_obj':variants[variant]['obj'],'material':'metal',
            'physical_parameter_source':'config/physics.json engineering assumptions; initial angle from reviewed door state'})
        qinit.append(angle)
        display=g.copy();tf=np.eye(4);tf[:3,:3]=Rinitial;tf[:3,3]=hinge;display.apply_transform(tf)
        visual_snapshot.add_geometry(display,geom_name=ident,node_name=ident)
        box=trimesh.creation.box(extents=[width,thickness,height]);box.apply_translation([width/2,0,height/2])
        tf=np.eye(4);tf[:3,:3]=Rinitial;tf[:3,3]=hinge;box.apply_transform(tf);collision_snapshot.append(box)
    key=ET.SubElement(xml,'keyframe');ET.SubElement(key,'key',name='initial',qpos=numbers(qinit))
    ET.indent(xml);ET.ElementTree(xml).write(root/'models/lab1112.xml',encoding='utf-8',xml_declaration=True)
    manifest['counts']={'architectural_components':len(meta['components']),'static_components':len(manifest['static']),
        'static_colliders':sum(len(v['collisions']) for v in manifest['static']),'door_leaves':len(manifest['leaves']),
        'hinges':len(qinit),'ordinary_doors':door_meta['ordinary_door_count']}
    manifest['bounds_m']=base.bounds.tolist()
    write_json(root/'scene.json',manifest)
    visual_snapshot.export(root/'assets/visual/lab1112_initial.glb')
    shutil.copy2(a.architecture_json,root/'source/architecture.json')
    shutil.copy2(a.doors/'assembly/door_instances.json',root/'source/door_instances.json')
    shutil.copy2(a.doors/'door_pose_overrides.json',root/'source/door_pose_overrides.json')
    trimesh.util.concatenate(collision_snapshot).export(root/'assets/collision/door_leaves_initial.obj')
    write_json(root/'source/provenance.json',{'architecture_sha256':digest(a.architecture),
        'door_snapshot_sha256':digest(a.doors/'assembly/lab1112_with_sam3d_doors.glb'),
        'original_point_cloud_not_included':True,'source_project':'reviewed lab1112 3DGS architecture + SAM3D generated ordinary door leaves',
        'physics_added_by':'scripts/build_scene.py and config/physics.json',
        'scale_provisional':True,'assumptions':cfg['parameter_basis']})
    print(json.dumps(manifest['counts']),flush=True)

if __name__=='__main__':main()
