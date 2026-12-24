"""Bounded map tuning, independent of navigation and saved map contents."""
import copy
import json
import math
from pathlib import Path

import numpy as np


DEFAULTS = {
    'display': dict(point_size=.016, point_shape='circle', max_points=600000,
                    min_height=-.1, max_height=2.7, labels=True, label_scale=.9,
                    grid=True, trajectory=True, path=True),
    'mapping': dict(voxel=.02, stride=2, limit=600000),
}
BOUNDS = {
    'point_size': (.004, .10), 'max_points': (20000, 1000000),
    'min_height': (-.5, 3.), 'max_height': (-.4, 4.), 'label_scale': (.5, 1.6),
    'voxel': (.005, .08), 'stride': (1, 8), 'limit': (100000, 2000000),
}


def validate_patch(current, patch):
    if not isinstance(patch, dict) or not patch or set(patch) - set(DEFAULTS):
        raise ValueError('参数分组无效')
    result = copy.deepcopy(current)
    for group, values in patch.items():
        if not isinstance(values, dict) or set(values) - set(DEFAULTS[group]):
            raise ValueError('参数名称无效')
        for key, value in values.items():
            default = DEFAULTS[group][key]
            if type(default) is bool:
                if type(value) is not bool:
                    raise ValueError(key + ' 必须为开关')
            elif type(default) is str:
                if value not in ('circle', 'square'):
                    raise ValueError('点形状无效')
            else:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(key + ' 必须为有限数值')
                low, high = BOUNDS[key]
                if not low <= value <= high:
                    raise ValueError(f'{key} 范围为 {low}～{high}')
                if type(default) is int:
                    if int(value) != value:
                        raise ValueError(key + ' 必须为整数')
                    value = int(value)
            result[group][key] = value
    if result['display']['min_height'] >= result['display']['max_height']:
        raise ValueError('显示最低高度必须小于最高高度')
    return result


def load_settings(path):
    try:
        return validate_patch(DEFAULTS, json.loads(Path(path).read_text()))
    except (OSError, ValueError, TypeError):
        return copy.deepcopy(DEFAULTS)


def save_settings(path, settings):
    path = Path(path)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(settings, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def preview_cloud(points, colors, display):
    """Filter only the visual copy; the planner retains every observed point."""
    selected = np.flatnonzero((points[:, 2] >= display['min_height']) &
                              (points[:, 2] <= display['max_height']))
    if len(selected) > display['max_points']:
        selected = selected[np.linspace(0, len(selected)-1, display['max_points'], dtype=int)]
    return points[selected], colors[selected]
