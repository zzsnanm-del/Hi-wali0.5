"""Versioned non-destructive snapshots, including native local tracking state.

Only load trusted files created inside this workspace, like native map pickles.
"""
import json
import pickle
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import open3d as o3d
from utils.object import BaseObject
from map_catalog import write_json


def restore_cloud(points,colors,normals):
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(points)
    if len(colors):cloud.colors=o3d.utility.Vector3dVector(colors)
    if len(normals):cloud.normals=o3d.utility.Vector3dVector(normals)
    return cloud


def restore_box(kind,values):
    if kind=='axis':return o3d.geometry.AxisAlignedBoundingBox(*values)
    return o3d.geometry.OrientedBoundingBox(*values)


def restore_object(cls,state):
    obj=cls.__new__(cls);obj.__dict__.update(state);return obj


class RuntimePickler(pickle.Pickler):
    def reducer_override(self,obj):
        if isinstance(obj,BaseObject):return restore_object,(type(obj),obj.__dict__)
        if isinstance(obj,o3d.geometry.PointCloud):
            return restore_cloud,(np.asarray(obj.points),np.asarray(obj.colors),np.asarray(obj.normals))
        if isinstance(obj,o3d.geometry.AxisAlignedBoundingBox):
            return restore_box,('axis',(obj.min_bound,obj.max_bound))
        if isinstance(obj,o3d.geometry.OrientedBoundingBox):
            return restore_box,('oriented',(obj.center,obj.R,obj.extent))
        return NotImplemented


def checkpoint_directory(directory):
    directory=Path(directory);pointer=directory/'checkpoint.json'
    if not pointer.exists():return None
    data=json.loads(pointer.read_text());version=data.get('version','')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',version):raise ValueError('地图快照编号无效')
    path=directory/'checkpoints'/version
    if path.resolve().parent!=(directory/'checkpoints').resolve():raise ValueError('快照路径越界')
    if not (path/'manifest.json').exists():raise ValueError('地图快照未完整提交')
    return path


def runtime_state(core,frames):
    lm=core.local_map_manager
    return dict(format=1,frames=frames,classes=core.visualizer.obj_classes.get_classes_arr(),
                global_map=core.global_map_manager.global_map,local_map=lm.local_map,
                graph=lm.graph,current_relations=lm.current_relations,to_be_eliminated=lm.to_be_eliminated,
                global_observations=lm.global_observations,local_idx=lm.curr_idx,
                keyframe_counter=core.keyframe_counter)


def restore_runtime(core,path):
    with open(path,'rb') as stream:data=pickle.load(stream)
    if data.get('format')!=1 or data['classes']!=core.visualizer.obj_classes.get_classes_arr():
        raise ValueError('快照格式或类别列表与当前模型不兼容')
    lm=core.local_map_manager;gm=core.global_map_manager
    gm.global_map=data['global_map'];gm.is_initialized=bool(gm.global_map)
    for name in ('local_map','graph','current_relations','to_be_eliminated','global_observations'):
        setattr(lm,name,data[name])
    lm.set_curr_idx(data['local_idx']);core.keyframe_counter=data['keyframe_counter']
    core.curr_frame_id=max(data['local_idx'],data['keyframe_counter'])
    for obj in gm.global_map+lm.local_map:obj.nav_goal=False
    return data['frames']


def save_checkpoint(directory,core,frames,metadata):
    """Caller drains native queues and holds map_lock. Never call end_process."""
    directory=Path(directory);parent=directory/'checkpoints';parent.mkdir(exist_ok=True)
    version=time.strftime('%Y%m%d_%H%M%S')+'-'+uuid.uuid4().hex[:8]
    stage=parent/('.pending-'+version);stage.mkdir()
    previous_path=core.cfg.map_save_path
    objects=core.global_map_manager.global_map+core.local_map_manager.local_map
    previous_object_paths=[(obj,obj.save_path) for obj in objects]
    try:
        core.cfg.map_save_path=str(stage/'map')
        core.global_map_manager.save_map()
        core.detector.save_layout()
        if core.global_map_manager.layout_map.wall_pcd is not None:
            o3d.io.write_point_cloud(str(stage/'map/wall.pcd'),core.global_map_manager.layout_map.wall_pcd)
    finally:
        core.cfg.map_save_path=previous_path
        for obj,path in previous_object_paths:obj.save_path=path
    with (stage/'runtime-state.pkl').open('wb') as stream:
        RuntimePickler(stream,protocol=5).dump(runtime_state(core,frames))
    for name in ('geometry.npz','geometry-config.json','objects.json','cloud.npz','instance-ids.json'):
        if (directory/name).exists():shutil.copy2(directory/name,stage/name)
    manifest=dict(metadata,format=1,version=version,frames=frames,objects=len(core.global_map_manager.global_map),
                  local_objects=len(core.local_map_manager.local_map),saved_at=time.time())
    write_json(stage/'manifest.json',manifest)
    stage.rename(parent/version)
    write_json(directory/'checkpoint.json',dict(version=version))
    write_json(directory/'map-session.json',manifest)
    return manifest
