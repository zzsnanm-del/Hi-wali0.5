import bpy,numpy as np,json
from mathutils import Matrix,Vector
from pathlib import Path
base=Path(__file__).resolve().parent
report=json.loads((base/'alignment.json').read_text());T=Matrix(report['source_to_aligned_matrix'])
source=bpy.data.objects.get('706-point_cloud')
assert source and source.type=='MESH'
# Gaussian attributes remain unchanged. Only the object transform is replaced.
source.matrix_world=T
source['axis_alignment_report']=str(base/'alignment.json')
source['metric_scale_verified']=False
src_collection=bpy.data.collections.new('HIGH_RES_GAUSSIANS_hidden');bpy.context.scene.collection.children.link(src_collection)
for o in list(bpy.data.objects):
 if o.type=='MESH' and len(o.data.vertices)>1000000 or o.type=='EMPTY':
  for c in list(o.users_collection):c.objects.unlink(o)
  src_collection.objects.link(o)
  if o.type=='EMPTY':o.matrix_world=T
  o.hide_set(True);o.hide_render=True
  for mod in o.modifiers:mod.show_viewport=False;mod.show_render=False
sample=np.load(base/'aligned_preview.npz');xyz=sample['xyz'];colors=sample['colors']
# Hide the ceiling in this preview only; preserve the complete source above.
mask=(xyz[:,2]>-.15)&(xyz[:,2]<3.9);xyz=xyz[mask];colors=colors[mask]
rng=np.random.default_rng(706);ids=rng.choice(len(xyz),min(40000,len(xyz)),replace=False);xyz=xyz[ids];colors=colors[ids]
r=.018
shape=np.array([[r,0,0],[-r,0,0],[0,r,0],[0,-r,0],[0,0,r],[0,0,-r]],dtype=np.float32)
verts=(xyz[:,None,:]+shape).reshape(-1,3).astype(np.float32)
tri=np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]],dtype=np.int32)
faces=(np.arange(len(xyz),dtype=np.int32)[:,None,None]*6+tri).reshape(-1,3)
mesh=bpy.data.meshes.new('ColoredReferencePreview');mesh.from_pydata(verts.tolist(),[],faces.tolist());mesh.update()
col=mesh.color_attributes.new(name='Color',type='BYTE_COLOR',domain='POINT')
rgba=np.ones((len(verts),4),dtype=np.float32);rgba[:,:3]=np.repeat(colors,6,axis=0);col.data.foreach_set('color_srgb',rgba.ravel())
preview=bpy.data.objects.new('706_ALIGNED_PREVIEW_ceiling_hidden',mesh)
preview_collection=bpy.data.collections.new('ALIGNED_PREVIEW');bpy.context.scene.collection.children.link(preview_collection);preview_collection.objects.link(preview)
preview['note']='Colored geometric reference only; high-resolution 3DGS is preserved in the hidden collection. Ceiling hidden only in preview.'
scene=bpy.context.scene;scene.unit_settings.system='METRIC';scene.unit_settings.scale_length=1
scene['metric_scale_verified']=False;scene['axis_alignment']='Z up, floor Z=0, XY along main walls; origin at fitted floor patch center.'
scene.render.engine='BLENDER_WORKBENCH'
for screen in bpy.data.screens:
 for area in screen.areas:
  if area.type=='VIEW_3D':
   space=area.spaces.active;space.shading.type='SOLID';space.shading.color_type='VERTEX';space.shading.light='FLAT';space.shading.show_shadows=False;space.shading.show_cavity=False
   space.overlay.show_axis_x=True;space.overlay.show_axis_y=True;space.overlay.show_axis_z=True;space.clip_end=500
   region=space.region_3d;region.view_location=Vector((0,-.4,1.4));region.view_distance=16;region.view_perspective='PERSP';region.view_rotation=Vector((10,-13,14)).to_track_quat('Z','Y')
bpy.ops.object.select_all(action='DESELECT');preview.select_set(True);bpy.context.view_layer.objects.active=preview
# Verify raw point coordinates and splat attributes survived unchanged.
co=np.empty(len(source.data.vertices)*3,dtype=np.float32);source.data.vertices.foreach_get('co',co)
a=np.memmap(report['source_ply'],dtype='<f4',mode='r',offset=1532,shape=(1728850,62))
assert np.array_equal(co.reshape(-1,3),a[:,:3])
attrs=['f_dc_0','opacity','scale_0','rot_0','f_rest_44']
indices=[6,54,55,58,53]
for name,idx in zip(attrs,indices):
 v=np.empty(len(a),dtype=np.float32);source.data.attributes[name].data.foreach_get('value',v);assert np.array_equal(v,a[:,idx]),name
assert abs(source.matrix_world.to_3x3().determinant()-1)<1e-5
text=bpy.data.texts.new('READ_ME_706_ALIGNMENT')
text.write('706 coordinate alignment\nZ: up. Fitted floor: Z=0. XY follow main walls.\nOriginal PLY untouched. No metric scale calibration performed.\nHigh-resolution Gaussian source is in HIGH_RES_GAUSSIANS_hidden, with its modifiers disabled for responsiveness. Raw vertex coordinates, SH, opacity, scale and quaternion attributes remain unchanged.\nThe colored preview uses 40000 samples and hides the ceiling only for visibility.\nTo return to full splat rendering, select the high-res source, enable visibility and its KIRI modifiers, then use KIRI Create Proxy / Copy source transforms and update. Do not apply native mesh transforms to the Gaussian source.\n')
output=str(Path.home() / '桌面/706/706_axes_aligned.blend')
bpy.ops.wm.save_as_mainfile(filepath=output,compress=True)
(base/'verification.json').write_text(json.dumps({'output':output,'raw_positions_unchanged':True,'checked_gaussian_attributes':attrs,'point_count':len(a),'preview_points':len(xyz),'rotation_determinant':source.matrix_world.to_3x3().determinant(),'metric_scale_verified':False},indent=2))
print('ALIGNED_BLEND_SAVED',output,flush=True)
