"""LightNav-0 本地预测 Token 契约校验与安全解码模块（纯解析，绝不下发运动指令）。

安全门控规则：
  1. 严格校验三级粗到细 RVQ 动作编码（<act_l0_*>、<act_l1_*>、<act_l2_*>，取值 0–255）；
  2. 校验解码后的 10×3 路点全为有限浮点值；
  3. 触发显式停止码或路点近似为零时强制归零；目标不可见（<opos_0>）时禁止触发运动。
"""
import re
import numpy as np


def decode_prediction(text, bundle, width, height):
    if not isinstance(text, str):
        raise ValueError('Model content is not text')
    pairs = [(int(a), int(b)) for a, b in re.findall(r'<act_l(\d+)_(\d+)>', text)]
    if [a for a, _ in pairs] != [0, 1, 2] or any(not 0 <= b < 256 for _, b in pairs):
        raise ValueError('Missing or invalid coarse-to-fine RVQ tokens')
    codes = [b for _, b in pairs]
    waypoints = bundle.decode_waypoints(codes)
    if waypoints.shape != (10, 3) or not np.isfinite(waypoints).all():
        raise ValueError('Invalid decoded trajectory')
    stop = bundle.is_stop(codes) or bool(np.allclose(waypoints, 0., atol=.005))
    if stop:
        waypoints = np.zeros((10, 3), dtype=np.float32)
    pointing = {'frame_size': [width, height]}
    for channel in ['apos', 'opos']:
        state, pixel, clamped = 'none', None, False
        axis = re.search(r'<' + channel + r'><pos_(\d+)><pos_(\d+)>', text)
        sentinel = re.search(r'<' + channel + r'><(novis|stop|rotl|rotr)>', text)
        grid = re.search(r'<' + channel + r'_(\d+)>', text)
        if axis:
            x, y = map(int, axis.groups())
            if not 0 <= x < 1000 or not 0 <= y < 1000:
                raise ValueError('Invalid pointing coordinate')
            pixel, state = [(x+.5)/1000*width, (y+.5)/1000*height], 'point'
            clamped = x in (0, 999) or y in (0, 999)
        elif sentinel:
            state = {'novis': 'not_visible', 'stop': 'stop', 'rotl': 'rot_left', 'rotr': 'rot_right'}[sentinel.group(1)]
        elif grid:
            tid = int(grid.group(1))
            if 1 <= tid <= 1296:
                col, row = (tid-1) % 48, (tid-1) // 48
                pixel, state = [(col+.5)/48*width, (row+.5)/27*height], 'point'
                clamped = col in (0, 47) or row in (0, 26)
            elif channel == 'opos' and tid == 0:
                state = 'not_visible'
            elif channel == 'apos' and tid in (1297, 1298, 1299):
                state = {1297: 'rot_left', 1298: 'rot_right', 1299: 'stop'}[tid]
        pointing[channel+'_px'], pointing[channel+'_state'] = pixel, state
        pointing[channel+'_clamped'] = clamped
    visible = {'point': True, 'not_visible': False}.get(pointing['opos_state'])
    return {'valid_prediction': True, 'raw_text': text, 'codes': codes,
            'waypoints': waypoints.tolist(), 'stop': stop, 'visible': visible,
            'pointing': pointing, 'stop_required_by_visibility': visible is not True,
            'motion_enabled': False}
