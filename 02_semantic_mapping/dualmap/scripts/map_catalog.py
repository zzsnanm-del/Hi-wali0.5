"""Independent map identities; legacy runs remain loadable without moving files."""
import json
import os
import re
import time
import uuid
from pathlib import Path


SCENE = os.environ.get('DUALMAP_SCENE_ID', 'replicacad_go2_apt1_v1')


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    temporary.replace(path)


def catalog(root):
    root = Path(root)
    result = []
    for parent in ('maps', 'runs'):
        for directory in sorted((root / parent).glob('*')):
            if not directory.is_dir():
                continue
            info_file = directory / 'map-info.json'
            saved = (directory / 'map-session.json').exists() and (directory / 'map/layout.pcd').exists()
            checkpoint_session=None
            if (directory/'checkpoint.json').exists():
                try:
                    pointer=json.loads((directory/'checkpoint.json').read_text())
                    version=pointer.get('version','')
                    if re.fullmatch(r'[A-Za-z0-9_-]{1,100}',version):
                        checkpoint=directory/'checkpoints'/version
                        if checkpoint.resolve().parent==(directory/'checkpoints').resolve() and (checkpoint/'map/layout.pcd').exists():
                            checkpoint_session=json.loads((checkpoint/'manifest.json').read_text());saved=True
                except (OSError,ValueError):pass
            if not info_file.exists() and not saved:
                continue
            try:
                info = json.loads(info_file.read_text()) if info_file.exists() else {}
                session = checkpoint_session or (json.loads((directory / 'map-session.json').read_text()) if saved else {})
            except (OSError, ValueError):
                continue
            result.append(dict(id=directory.name, name=info.get('name', '历史地图 ' + directory.name),
                               path=str(directory), saved=saved, scene=info.get('scene', session.get('scene', 'replicacad_go2_apt1_v1')),
                               frames=session.get('frames', 0), objects=session.get('objects', 0),
                               geometry_points=session.get('geometry_points', 0)))
    return [item for item in result if item['scene'] == SCENE]


def resolve(root, map_id, saved_only=True):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', map_id):
        raise ValueError('无效地图编号')
    item = next((item for item in catalog(root) if item['id'] == map_id), None)
    if item is None or (saved_only and not item['saved']):
        raise ValueError('地图尚未保存或不存在')
    if item['scene'] != SCENE:
        raise ValueError('地图与当前仿真场景不匹配')
    return Path(item['path'])


def create(root, name):
    name = name.strip() or time.strftime('语义地图 %m-%d %H:%M')
    if len(name) > 64 or any(ord(c) < 32 for c in name):
        raise ValueError('地图名称限 64 个字符')
    directory = Path(root) / 'maps' / ('map-' + time.strftime('%Y%m%d_%H%M%S') + '-' + uuid.uuid4().hex[:6])
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'map-info.json', dict(id=directory.name, name=name, scene=SCENE, created=time.time()))
    return directory


def display_objects(records):
    """Identical label policy in map and physics windows, independent of occlusion."""
    return [obj for obj in records if obj['label'] != 'unknown'
            and not (obj.get('layer') == 'local' and obj.get('observations', 0) <= 2)]


def label_position(obj):
    lo, hi = obj['bounds']
    return ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + .10)
