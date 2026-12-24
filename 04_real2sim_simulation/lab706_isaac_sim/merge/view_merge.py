"""Read-only review of the composed USD geometry; not a simulation loop."""
from pathlib import Path
import json,time
import numpy as np
import trimesh,viser
root=Path(__file__).resolve().parents[1]
data=json.loads((root/'assets/visible_meshes.json').read_text());alignment=json.loads((root/'config/merge_alignment.json').read_text())
variants={'原始楼道试拼':(data,alignment,'lab1112_with_706_preview.glb')}
if (root/'assets/visible_meshes_scaled.json').exists():
    variants['楼道平面缩小6.66%（门宽不变）']=(json.loads((root/'assets/visible_meshes_scaled.json').read_text()),json.loads((root/'config/merge_alignment_scaled.json').read_text()),'lab1112_with_706_scaled_preview.glb')
if (root/'assets/visible_meshes_styled.json').exists():
    variants['原始楼道试拼']=(json.loads((root/'assets/visible_meshes_styled.json').read_text()),alignment,'lab1112_with_706_styled.glb')
if (root/'assets/visible_meshes_scaled_styled.json').exists():
    variants['楼道平面缩小6.66%（门宽不变）']=(json.loads((root/'assets/visible_meshes_scaled_styled.json').read_text()),json.loads((root/'config/merge_alignment_scaled.json').read_text()),'lab1112_with_706_scaled_styled.glb')
server=viser.ViserServer(host='127.0.0.1',port=8080);server.gui.configure_theme(dark_mode=True);server.scene.set_up_direction('+z')
server.scene.set_background_image(np.full((8,8,3),[31,38,46],np.uint8))
handles=[]
for vi,(name,(records,report,glb)) in enumerate(variants.items()):
    scene=trimesh.Scene()
    for i,rec in enumerate(records):
        vertices=np.array(rec['vertices'],dtype='float32');faces=np.array(rec['faces'],dtype='uint32')
        color=tuple(int(255*max(0,min(v,1))) for v in rec['color'])
        opacity=rec.get('opacity',1.)
        h=server.scene.add_mesh_simple('/model/'+str(vi)+'/'+str(i),vertices,faces,color=color,side='double',opacity=opacity,visible=False)
        handles.append((h,rec['role'],name,opacity));g=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
        g.visual=trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(baseColorFactor=[*color,round(opacity*255)],roughnessFactor=.95,metallicFactor=0.,alphaMode='BLEND' if opacity<1 else 'OPAQUE',doubleSided=True))
        scene.add_geometry(g,node_name=rec['path'].replace('/','_'))
    scene.export(root/glb)
server.gui.add_markdown('## 七楼楼道 + 706试拼\n706缩放始终为1。原版与楼道平面试缩版可切换，原资产与备份保留。')
mode=server.gui.add_dropdown('尺寸版本',options=list(variants),initial_value=list(variants)[-1])
show_room=server.gui.add_checkbox('显示706',initial_value=True)
furniture=server.gui.add_checkbox('显示706家具',initial_value=True)
alpha=server.gui.add_slider('706墙体透明度',min=.05,max=1.,step=.05,initial_value=1.)
show_corridor=server.gui.add_checkbox('显示楼道',initial_value=True)
show_labels=server.gui.add_checkbox('显示门号与对齐标记',initial_value=True)
top=server.gui.add_button('俯视706与门位');local=server.gui.add_button('近看706');overview=server.gui.add_button('整个七楼')
info=server.gui.add_markdown('')
server.gui.add_markdown('缩小版按03—05这组候选门距约束；未证明整条楼道都有相同比例误差。9.80m实测支廊等尺寸也会随试缩版改变，需要在正式版本中单独保留/复核。门高未改变。网页是静态几何预览；USD保留物理属性。')
if (root/'config/unified_appearance.json').exists():
    style=json.loads((root/'config/unified_appearance.json').read_text());server.gui.add_markdown(f"墙体顶面已统一为约{style['wall_height_m']:.3f}m；白色哑光墙、深灰地板、透明玻璃。只调整门洞以上的高处墙体，门洞净高和家具未改。")
labels=[];label_positions=[]
arch=json.loads((root/'assets/corridor/source/architecture.json').read_text());s=json.loads((root/'assets/corridor/scene.json').read_text())['scale_m_per_source_unit_provisional']
for d in arch['doors']:
    if d.get('wall_id')!='wall_02':continue
    pos=np.array(d['opening_vertices'])[[0,3]].mean(0)*s;pos[2]=5.
    labels.append(server.scene.add_label('/labels/'+d['id'],d['id'].replace('door_','')+(' 单' if d['door_type_hypothesis']=='single' else ' 双'),position=pos))
    label_positions.append(pos.copy())
pred=np.array(alignment['second_door']['transformed_room_double_center_m']);pred[2]=.15
u=np.array(alignment['world_from_room706'])[:3,0]
pred_line=np.array([pred-u*.84,pred+u*.84])
server.scene.add_line_segments('/706_double_expected',points=(pred_line+[.25,0,.05])[None].astype('float32'),colors=(255,180,40),line_width=6)
labels.append(server.scene.add_label('/labels/expected','706原双门位置',position=pred+[.4,0,5.]))
def redraw(_=None):
    for h,role,name,opacity in handles:
        h.visible=name==mode.value and (show_corridor.value if role=='corridor' else show_room.value and (furniture.value or role!='room_furniture'))
        h.opacity=alpha.value if role=='room_wall' else opacity
    for h in labels:h.visible=show_labels.value
    r=variants[mode.value][1]
    for h,pos in zip(labels,label_positions):
        pp=pos.copy()
        if 'corridor_planar_layout_factor' in r:
            anchor=np.array(alignment['anchor']['corridor_opening_center_m']);pp[:2]=anchor[:2]+r['corridor_planar_layout_factor']*(pp[:2]-anchor[:2])
        h.position=pp
    if 'corridor_planar_layout_factor' in r:
        info.content=f"**楼道平面：{r['corridor_planar_layout_factor']:.5f}倍；706：1.000倍。**\n\n两门中心距：{r['second_door']['original_corridor_pair_distance_m']:.3f} → {r['second_door']['corrected_corridor_pair_distance_m']:.3f} m。与706沿墙剩余偏差约{abs(r['second_door']['remaining_along_wall_error_m'])*100:.2f} cm。单/双门净宽仍为0.975/1.68 m。"
    else:info.content=f"**原始楼道尺寸**\n\n706双门最接近05号门，沿墙仍差{r['second_door']['candidates'][0]['abs_error_m']:.3f} m。"
for c in [mode,show_room,furniture,alpha,show_corridor,show_labels]:c.on_update(redraw)
fp=np.array(alignment['room_footprint_world_xy_m']);target=np.r_[fp.mean(0),1.]
allpoints=np.concatenate([np.array(rec['vertices']) for rec in data]);allcenter=(allpoints.min(0)+allpoints.max(0))/2
def focus(client,mode='local'):
    if mode=='top':eye=target+[0,0,22];up=(0,1,0);look=target
    elif mode=='whole':look=allcenter;eye=look+[34,-35,43];up=(0,0,1)
    else:look=target;eye=look+[13,-11,16];up=(0,0,1)
    with client.atomic():client.camera.position=eye;client.camera.look_at=look;client.camera.up_direction=up;client.camera.fov=np.deg2rad(55);client.camera.near=.03;client.camera.far=1000
@server.on_client_connect
def connect(client):focus(client)
@top.on_click
def top_view(e):
    if e.client:focus(e.client,'top')
@local.on_click
def local_view(e):
    if e.client:focus(e.client)
@overview.on_click
def whole_view(e):
    if e.client:focus(e.client,'whole')
redraw();print('MERGED_PREVIEW_READY',len(data),flush=True)
while True:time.sleep(1)
