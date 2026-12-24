"""Add physical door leaves and a separate linked animation-demo scene to an open .blend."""
import argparse,hashlib,json,math,struct,sys
from pathlib import Path
import bpy
from mathutils import Vector,Matrix

parser=argparse.ArgumentParser();parser.add_argument('--package-root',type=Path,required=True)
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:]);root=args.package_root.resolve()
sys.path.insert(0,str(root/'scripts'))
from door_geometry import frame_components,leaf_components,geometry,linear_rgb,leaf_center_world
cfg=json.loads((root/'config/doors.json').read_text())
source=bpy.context.scene
if source.name=='706_Door_Demo':source=bpy.data.scenes[source['physical_scene_name']]
bpy.context.window.scene=source;source.frame_set(1)

def original_signature():
    digest=hashlib.sha256()
    for ob in sorted(source.objects,key=lambda o:o.name):
        if ob.get('door_revision'):continue
        digest.update(ob.name.encode());digest.update(repr([list(r) for r in ob.matrix_world]).encode())
        if ob.type=='MESH':
            for v in ob.data.vertices:digest.update(struct.pack('fff',*v.co))
            for f in ob.data.polygons:digest.update(repr(tuple(f.vertices)).encode())
        if ob.rigid_body:
            rb=ob.rigid_body;digest.update(repr((rb.type,rb.mass,rb.friction,rb.restitution,rb.collision_shape,rb.kinematic)).encode())
    return digest.hexdigest()

before=original_signature()
# Idempotence: replace only assets authored by this builder.
old_demo=bpy.data.scenes.get('706_Door_Demo')
if old_demo:bpy.data.scenes.remove(old_demo)
for ob in list(bpy.data.objects):
    if ob.get('door_revision'):bpy.data.objects.remove(ob,do_unlink=True)
collection=bpy.data.collections.get('706_DOORS') or bpy.data.collections.new('706_DOORS')
if collection.name not in source.collection.children:source.collection.children.link(collection)
materials={}
for name,entry in cfg['materials'].items():
    material=bpy.data.materials.get('Door706_'+name) or bpy.data.materials.new('Door706_'+name)
    material.use_nodes=True;color=(*linear_rgb(entry['srgb_hex']),1.)
    material.diffuse_color=color;bsdf=material.node_tree.nodes.get('Principled BSDF');bsdf.inputs['Base Color'].default_value=color;bsdf.inputs['Roughness'].default_value=entry['roughness'];materials[name]=material

def add_mesh(name,item,category,identity,offset=(0.,0.,0.),center_origin=False):
    verts,faces=geometry(item);origin=Vector(item['center']) if center_origin else Vector((0,0,0))
    data=bpy.data.meshes.new(name+'_Mesh');data.from_pydata([Vector(v)-origin for v in verts],[],faces);data.update()
    ob=bpy.data.objects.new(name,data);collection.objects.link(ob);ob.location=Vector(offset)+origin
    ob.data.materials.append(materials[item['material']]);ob.color=materials[item['material']].diffuse_color
    ob['semantic_class']=category;ob['instance_id']=identity;ob['door_revision']=cfg['revision'];return ob

def body(ob,active,mass=1.):
    bpy.ops.object.select_all(action='DESELECT');ob.select_set(True);bpy.context.view_layer.objects.active=ob
    bpy.ops.rigidbody.object_add();rb=ob.rigid_body;rb.type='ACTIVE' if active else 'PASSIVE';rb.mass=mass;rb.collision_shape='BOX';rb.friction=.5;rb.restitution=0.;rb.use_margin=True;rb.collision_margin=.001
    if active:rb.use_deactivation=False

frames={}
for opening in cfg['openings']:
    frames[opening['id']]={}
    for item in frame_components(opening):
        ob=add_mesh(opening['frame_id']+'_'+item['name'],item,'door_frame',opening['frame_id'],center_origin=True)
        body(ob,False);frames[opening['id']][item['name']]=ob
leaves={};hinges=[]
for leaf in cfg['leaves']:
    parts=leaf_components(leaf);ob=add_mesh(leaf['id'],parts[0],'door_leaf',leaf['id'],leaf['hinge_position_m'],True)
    body(ob,True,leaf['mass_kg']);ob['hinge_position_m']=leaf['hinge_position_m'];ob['opening_sign']=leaf['opening_sign'];ob['door_height_m']=leaf['height_m'];ob['door_width_m']=leaf['width_m'];leaves[leaf['id']]=ob
    for item in parts[1:]:
        decoration=add_mesh(leaf['id']+'_'+item['name'],item,'door_leaf',leaf['id'],leaf['hinge_position_m'])
        decoration.parent=ob;decoration.matrix_parent_inverse=Matrix.Identity(4);decoration.location=-Vector(parts[0]['center'])
    hinge=bpy.data.objects.new(leaf['id']+'_HINGE',None);collection.objects.link(hinge);hinge.empty_display_type='ARROWS';hinge.empty_display_size=.10
    hinge.location=(leaf['hinge_position_m'][0],leaf['hinge_position_m'][1],leaf['bottom_gap_m']+leaf['height_m']/2)
    hinge['door_revision']=cfg['revision'];hinge['door_id']=leaf['id'];hinge['limits_degrees']=leaf['limits_deg']
    bpy.ops.object.select_all(action='DESELECT');hinge.select_set(True);bpy.context.view_layer.objects.active=hinge;bpy.ops.rigidbody.constraint_add()
    constraint=hinge.rigid_body_constraint;constraint.type='HINGE';constraint.object1=frames[leaf['opening_id']]['LeftJamb' if leaf['panel_side']==1 else 'RightJamb'];constraint.object2=ob
    constraint.disable_collisions=True;constraint.use_limit_ang_z=True;constraint.limit_ang_z_lower=math.radians(leaf['limits_deg'][0]);constraint.limit_ang_z_upper=math.radians(leaf['limits_deg'][1]);constraint.use_override_solver_iterations=True;constraint.solver_iterations=50
    hinges.append(hinge.name)
bpy.context.view_layer.update()
assert original_signature()==before,'Existing model or rigid body settings changed'
# An independent scene previews keyframed opening without simulating the source objects.
demo=bpy.data.scenes.new('706_Door_Demo');demo['door_demo_scene']=True;demo['physical_scene_name']=source.name;demo['door_config_json']=json.dumps(cfg);demo['demo_mode']='Keyframed preview; physical hinge objects remain in the source scene.'
demo.render.fps=24;demo.frame_start=1;demo.frame_end=240
source_door_names={ob.name for ob in collection.objects}
static=[]
for ob in source.objects:
    if ob.name in source_door_names:continue
    if ob.type=='MESH' and not ob.get('semantic_class'):continue
    if ob.type in ('CAMERA','LIGHT'):continue
    if ob.type=='EMPTY' and not any(c.get('semantic_class') for c in ob.children):continue
    demo.collection.objects.link(ob);static.append(ob)
for opening in cfg['openings']:
    for ob in frames[opening['id']].values():demo.collection.objects.link(ob)
for leaf in cfg['leaves']:
    original=leaves[leaf['id']];copy=original.copy();copy.name='DEMO_'+leaf['id'];copy.animation_data_clear();demo.collection.objects.link(copy)
    if copy.rigid_body:copy.rigid_body.kinematic=True
    for child in original.children:
        decoration=child.copy();decoration.name='DEMO_'+child.name;demo.collection.objects.link(decoration);decoration.parent=copy
    for frame,single_angle,double_angle in [(1,0,0),(48,90,0),(96,90,90),(144,90,90),(192,0,0),(240,0,0)]:
        center,angle=leaf_center_world(leaf,single_angle if leaf['opening_id']=='SINGLE' else double_angle)
        copy.location=center;copy.rotation_euler=(0.,0.,angle);copy.keyframe_insert(data_path='location',frame=frame);copy.keyframe_insert(data_path='rotation_euler',frame=frame)
    # Keep handles' local transforms identical to those in the physical source.
    copy['preview_only']=True
for ob in static:
    if ob.type=='MESH' and ob.get('semantic_class') in ('wall','floor'):ob.display_type='SOLID'
# View aligned with the wall containing both doors.
eye=Vector((0.,-5.8,6.3));target=Vector((0.,3.25,1.05))
for window in bpy.context.window_manager.windows:
    window.scene=demo
    for area in window.screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active;space.shading.type='SOLID';space.shading.color_type='MATERIAL';space.shading.light='STUDIO';space.overlay.show_overlays=False;space.show_region_ui=True
            region=space.region_3d;region.view_location=target;region.view_distance=(eye-target).length;region.view_rotation=(eye-target).to_track_quat('Z','Y');region.view_perspective='PERSP'
demo.frame_set(1)
for ob in demo.objects:ob.hide_set(False,view_layer=demo.view_layers[0])
for ob in demo.objects:ob.select_set(False,view_layer=demo.view_layers[0])
assert demo.rigidbody_world is None,'Preview must not run the physical world'
assert all(not leaves[x['id']].rigid_body.kinematic for x in cfg['leaves'])
assert original_signature()==before
source['door_mechanism_revision']=cfg['revision'];source['door_config_summary']='Single .975m, double 1.680m clear openings; three active leaves and limited Z hinges.'
text=bpy.data.texts.get('README_706_DOORS') or bpy.data.texts.new('README_706_DOORS');text.clear();text.write('706_Door_Demo is an animation preview. The original scene '+source.name+' contains the physical rigid bodies and hinge constraints. Open with open_706_doors.sh for controls. Door mass, height and handing are estimates.\n')
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath,compress=True)
report={'passed':True,'revision':cfg['revision'],'blend_file_name':Path(bpy.data.filepath).name,'physical_scene':source.name,'demo_scene':demo.name,'demo_is_keyframed_preview':True,'physical_leaf_objects':list(leaves),'physical_hinge_constraints':hinges,'physical_leaves_are_dynamic':True,'existing_object_signature_before':before,'existing_object_signature_after':original_signature(),'new_mesh_objects':30,'opening_clear_widths_m':[.975,1.68],'animation_frames':[1,48,96,144,192,240]}
(root/'reports/blender_doors_build.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('706_BLENDER_DOORS_BUILT '+json.dumps(report),flush=True)
