"""CPU Viser view of the fused PLY, raw RGB-D frames and camera trajectory."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys,json,time,threading
from pathlib import Path
import numpy as np
import viser
import viser.transforms as vt
sys.path.insert(0,'/source')
from lingbot_map.utils.geometry import unproject_depth_map_to_point_map
ROOT=Path('/output');EX=ROOT/'exports';meta=json.loads((EX/'corridor_dense_fused.json').read_text());manifest=json.loads((ROOT/'run_manifest.json').read_text())
DT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1'),('confidence','<f4'),('observation_count','<u4')])
vertices=np.memmap(EX/meta['asset'],dtype=DT,offset=meta['ply_header_bytes'],shape=(meta['vertices'],),mode='r')
preview_ids=np.linspace(0,len(vertices)-1,min(10_000_000,len(vertices)),dtype=np.int64)
preview=vertices[preview_ids];del vertices,preview_ids;vertices=preview
camera=np.load(ROOT/'cameras.npz');poses=camera['camera_to_world'];K=camera['intrinsic'];times=camera['time_seconds'];centers=poses[:,:3,3]
files=sorted((ROOT/'predictions').glob('frame_*.npz'));N=len(files)
def frame_data(i):
    with np.load(files[i]) as f:return {k:f[k] for k in ['images','depth','depth_conf','extrinsic','intrinsic']}
initial=frame_data(0);server=viser.ViserServer(host='127.0.0.1',port=8080)
server.gui.configure_theme(dark_mode=True,control_layout='collapsible');server.scene.set_background_image(np.full((24,24,3),[27,34,43],np.uint8))
server.gui.add_markdown(f'## 楼道 corridor · LingBot-Map\n全片{N:,}帧；融合点云 **{meta["vertices"]:,}点**。原始推理数据和完整PLY保存在服务器。')
if 'selection_policy' in manifest:
    cfg=manifest['native_parsed_args']
    server.gui.add_markdown(f'本轮配置：**{manifest["sample_fps"]:.2f}帧/秒，{cfg["mode"]}，关键帧间隔{manifest["resolved_keyframe_interval"]}**。'+(f'窗口{cfg["window_size"]}，重叠{cfg["overlap_keyframes"]}个关键帧；采用项目原生跨窗对齐。' if cfg['mode']=='windowed' else ''))
mode=server.gui.add_dropdown('显示内容',('融合稠密点云','当前帧原始深度'),initial_value='融合稠密点云')
max_budget=min(10_000_000,len(vertices));min_budget=min(100_000,max_budget)
budget=server.gui.add_slider('显示点数上限',min=min_budget,max=max_budget,step=min(100_000,max_budget),initial_value=min(2_000_000,max_budget))
threshold=server.gui.add_slider('置信度下限',min=1.5,max=10.,step=.1,initial_value=2.)
observations=server.gui.add_slider('体素观测数下限',min=1,max=20,step=1,initial_value=1)
voxel=meta['voxel_source_units'];size=server.gui.add_slider('点大小',min=voxel*.5,max=voxel*12,step=voxel*.25,initial_value=voxel*9)
show_path=server.gui.add_checkbox('显示相机轨迹',initial_value=True)
current=server.gui.add_slider('当前视频帧',min=0,max=N-1,step=1,initial_value=0)
playing=server.gui.add_checkbox('自动播放当前帧',initial_value=False)
image=server.gui.add_image(initial['images'][::2,::2],label='对应视频画面')
fit_button=server.gui.add_button('查看点云全景');enter=server.gui.add_button('进入当前相机视角')
status=server.gui.add_markdown('准备显示…')
server.gui.add_markdown('PLY使用全部518×294预测像素，经置信度过滤与体素融合；网页使用最多1000万点的均匀预览池，显示上限只影响预览。\n\n**尺度未校准、重力方向未校正。** 点云来自本次视频，未混入旧楼道模型；当前不是三角网格或碰撞场景。')
path=server.scene.add_line_segments('/camera_path',points=np.stack([centers[:-1],centers[1:]],axis=1).astype(np.float32),colors=(75,210,224),line_width=2)
dirty=threading.Event();dirty.set();state={'bounds':np.percentile(np.c_[vertices['x'][::10],vertices['y'][::10],vertices['z'][::10]],[1,99],axis=0)}
R0=poses[0,:3,:3];up=-R0[:,1]
def fit(client):
    low,high=state['bounds'];center=(low+high)/2;corners=np.array([[x,y,z] for x in [low[0],high[0]] for y in [low[1],high[1]] for z in [low[2],high[2]]])
    direction=R0@np.array([.3,-1.4,-.8]);direction/=np.linalg.norm(direction)
    right=np.cross(up,direction);right/=np.linalg.norm(right);vertical=np.cross(direction,right);q=corners-center;dep=q@direction;fov=np.deg2rad(60)
    aspect=max(.2,client.camera.aspect);distance=1.2*max(np.max(dep+abs(q@right)/(np.tan(fov/2)*aspect)),np.max(dep+abs(q@vertical)/np.tan(fov/2)),.3)
    with client.atomic():client.camera.up_direction=up;client.camera.position=center+direction*distance;client.camera.look_at=center;client.camera.fov=fov
@server.on_client_connect
def connect(client):fit(client)
@fit_button.on_click
def on_fit(event):
    if event.client:fit(event.client)
@enter.on_click
def on_enter(event):
    if not event.client:return
    i=int(current.value);R=poses[i,:3,:3];t=centers[i]
    with event.client.atomic():
        event.client.camera.up_direction=-R[:,1];event.client.camera.position=t;event.client.camera.look_at=t+R[:,2]
        event.client.camera.fov=float(2*np.arctan(manifest['input_tensor_shape'][2]/(2*K[i,1,1])))
for control in [mode,budget,threshold,observations,size,current,show_path,playing]:control.on_update(lambda _:dirty.set())
cloud_key=None;last_frame=-1;clock=None
while True:
    dirty.wait(.08 if playing.value else None);dirty.clear();i=int(current.value);now=time.monotonic()
    if playing.value:
        if clock is None or i!=clock[2]:clock=(now,float(times[i]),i)
        target=clock[1]+now-clock[0]
        next_i=int(np.clip(np.searchsorted(times,target,side='right')-1,0,N-1))
        if next_i==N-1:playing.value=False
        if next_i!=i:current.value=next_i;i=next_i;clock=(clock[0],clock[1],i)
    else:clock=None
    key=(mode.value,int(budget.value),float(threshold.value),int(observations.value),float(size.value),i if mode.value!='融合稠密点云' else None)
    if key!=cloud_key:
        if mode.value=='融合稠密点云':
            valid=(vertices['confidence']>=threshold.value)&(vertices['observation_count']>=observations.value)
            ids=np.flatnonzero(valid);eligible=len(ids)
            if len(ids)>budget.value:ids=ids[np.linspace(0,len(ids)-1,int(budget.value),dtype=np.int64)]
            p=np.c_[vertices['x'][ids],vertices['y'][ids],vertices['z'][ids]];rgb=np.c_[vertices['red'][ids],vertices['green'][ids],vertices['blue'][ids]]
        else:
            f=frame_data(i);p=unproject_depth_map_to_point_map(f['depth'][None],f['extrinsic'][None],f['intrinsic'][None])[0].reshape(-1,3);rgb=f['images'].reshape(-1,3)
            valid=np.isfinite(p).all(1)&(f['depth_conf'].reshape(-1)>=threshold.value)&(f['depth'].reshape(-1)>0);p=p[valid];rgb=rgb[valid];eligible=len(p)
        server.scene.add_point_cloud('/dense_cloud',points=p.astype(np.float32),colors=rgb,point_size=float(size.value),point_shape='circle',point_shading='flat')
        if len(p):state['bounds']=np.percentile(p,[1,99],axis=0)
        displayed=len(p);cloud_key=key
    path.visible=show_path.value
    if last_frame!=i:
        f=frame_data(i);image.image=f['images'][::2,::2];h,w=f['images'].shape[:2]
        server.scene.add_camera_frustum('/current_camera',fov=float(2*np.arctan(h/(2*K[i,1,1]))),aspect=w/h,scale=voxel*30,color=(246,190,83),wxyz=vt.SO3.from_matrix(poses[i,:3,:3]).wxyz,position=centers[i],image=f['images'][::4,::4])
        last_frame=i
    status.content=f'当前显示 **{displayed:,}点** / 预览池筛选后{eligible:,}点；完整PLY共{meta["vertices"]:,}点。\n\n视频帧{i}/{N-1}，时间{times[i]:.1f}秒；单位为未校准模型单位。'
