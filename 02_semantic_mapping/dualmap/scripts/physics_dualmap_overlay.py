"""DualMap display and leased UI requests inside the existing physics viewer.

Only controller exports are read. This module never reads simulator truth or
sends velocity commands; all requests pass through the existing controller gates.
"""
import json
import math
import os
from types import SimpleNamespace
import time
import uuid
from pathlib import Path

import numpy as np
from map_catalog import display_objects, label_position


class DualMapOverlay:
    def __init__(self, server, run):
        self.server, self.run = server, Path(run)
        self.cloud_mtime = 0.
        self.requested = '等待操作'
        if os.environ.get('DUALMAP_THREE_VIEW')!='1':
            with server.gui.add_folder('DualMap 导航', expand_by_default=True):
                server.gui.add_markdown('**同场景语义导航**\n\n橙色：执行路径 · 蓝色：原生规划 · 青色：视觉估计轨迹 · 金色：目标框。')
                self.info = server.gui.add_markdown('等待 DualMap 控制器…')
                self.text = server.gui.add_text('目标描述', initial_value='chair')
                server.gui.add_button('1 查询并规划').on_click(lambda _: self.send('query:' + self.text.value))
                server.gui.add_button('2 执行路径').on_click(lambda _: self.send('follow'))
                server.gui.add_button('停止机器人', color='red').on_click(lambda _: self.send('stop'))
                with server.gui.add_folder('建图和图层', expand_by_default=False):
                    self.mapping = server.gui.add_button('采集建图路线')
                    self.mapping.on_click(lambda _: self.send('map_route'))
                    server.gui.add_button('保存在线地图快照').on_click(lambda _: self.send('save'))
                    server.gui.add_button('重载已保存地图').on_click(lambda _: self.send('reload'))
                    self.show_cloud = server.gui.add_checkbox('叠加语义点云', initial_value=True)
                    self.show_layout = server.gui.add_checkbox('叠加建图地面', initial_value=False)
                    self.show_labels = server.gui.add_checkbox('显示物体标签', initial_value=True)
                    self.show_native = server.gui.add_checkbox('显示原生规划全路径', initial_value=True)
                self.request_info = server.gui.add_markdown('操作状态：等待操作')
        else:
            self.info=SimpleNamespace(content='');self.mapping=SimpleNamespace(disabled=False)
            self.request_info=SimpleNamespace(content='')
            self.show_cloud=SimpleNamespace(value=False);self.show_layout=SimpleNamespace(value=False)
            self.show_labels=SimpleNamespace(value=True);self.show_native=SimpleNamespace(value=True)
        self.root = server.scene.add_frame('/dualmap', show_axes=False)
        self.objects = server.scene.add_frame('/dualmap/objects', show_axes=False)
        self.native = server.scene.add_frame('/dualmap/native', show_axes=False)
        self.cloud_handle = self.layout_handle = None
        self.object_labels={};self.map_dir=None
        self.last_target = None
        self.last_update = 0.

    def send(self, command):
        # Reject requests made against a disconnected/stale control process.
        state_file = self.run / 'physics-overlay.json'
        if command != 'stop' and (not state_file.exists() or time.time() - state_file.stat().st_mtime > 3.):
            self.request_info.content = '控制器未就绪，请等待视觉定位和控制器恢复。'
            return
        request = dict(id=uuid.uuid4().hex, created=time.time(), command=command)
        path = self.run / 'physics-ui-command.json'
        temporary = path.with_name('physics-ui-command.' + request['id'] + '.tmp')
        temporary.write_text(json.dumps(request))
        temporary.replace(path)
        self.requested = command
        self.request_info.content = '已发送：' + command

    def line(self, name, points, color, height, width):
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or len(p) < 2:
            self.server.scene.add_frame(name, show_axes=False).visible = False
            return
        xyz = np.c_[p[:, :2], np.full(len(p), height)]
        self.server.scene.add_line_segments(name, points=np.stack([xyz[:-1], xyz[1:]], axis=1),
                                             colors=color, line_width=width, visible=True)

    def update(self):
        if time.monotonic() - self.last_update < .10:
            return
        self.last_update = time.monotonic()
        options=self.run/'overlay-options.json'
        visible=json.loads(options.read_text()).get('visible',True) if options.exists() else True
        state_file = self.run / 'physics-overlay.json'
        if not state_file.exists():
            return
        d = json.loads(state_file.read_text())
        stale = time.time() - state_file.stat().st_mtime > 3.
        self.root.visible = not stale and visible
        self.mapping.disabled = bool(d.get('mapper', {}).get('transitioning'))
        state = d['control']
        mapper = d.get('mapper', {})
        target = d.get('target')
        self.info.content = (f"状态：**{'控制器连接中断' if stale else state['state']}**\n\n"
            f"位姿：{'仿真真值' if state.get('pose_source')=='simulation' else '视觉估计'} · 全局物体：{mapper.get('global_objects', 0)}\n\n"
            f"目标：{target.get('label', '—') if target else '—'} · 路径点：{state['path_points']}\n\n"
            f"速度：{state['command'][0]:.2f} m/s · 转速：{state['command'][1]:.2f} rad/s")
        ack = d.get('ui_ack')
        if ack:
            self.request_info.content = f"已接收：{ack['command']} · {state['state']}"
        pose = state.get('estimated_base_pose')
        if pose is not None:
            x, y, yaw = pose
            self.server.scene.add_frame('/dualmap/estimated_base', position=(x, y, .36),
                wxyz=(math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)), axes_length=.35, axes_radius=.009)
        self.line('/dualmap/execution', d.get('path', []), (255, 115, 15), .14, 7.)
        self.line('/dualmap/trajectory', d.get('trajectory', []), (20, 210, 230), .08, 3.)
        map_dir=Path(d.get('map_dir',str(self.run)))
        if self.map_dir!=map_dir:
            for handle in self.object_labels.values():handle.remove()
            self.object_labels={};self.cloud_mtime=0.;self.map_dir=map_dir
            if self.cloud_handle is not None:self.cloud_handle.visible=False
            if self.layout_handle is not None:self.layout_handle.visible=False
        native_file = map_dir / 'query-result.json'
        if native_file.exists():
            native = json.loads(native_file.read_text())
            self.line('/dualmap/native/line', native.get('global_path', []), (50, 110, 255), .10, 3.)
        self.native.visible = self.show_native.value and len(d.get('path', [])) > 1
        if target:
            bounds = np.asarray(target['bounds']); center = bounds.mean(axis=0)
            self.server.scene.add_box('/dualmap/target', dimensions=tuple(np.maximum(bounds[1] - bounds[0], .03)),
                position=tuple(center), color=(255, 195, 25), opacity=.3)
            self.server.scene.add_label('/dualmap/target_label', '目标 ' + target['label'],
                position=tuple(center + [0, 0, .65]), font_screen_scale=1.2)
            self.last_target = target
        elif self.last_target:
            self.server.scene.add_frame('/dualmap/target', show_axes=False).visible = False
            self.server.scene.add_frame('/dualmap/target_label', show_axes=False).visible = False
            self.last_target = None
        cloud_file = map_dir / 'cloud.npz'
        if cloud_file.exists() and cloud_file.stat().st_mtime > self.cloud_mtime:
            with np.load(cloud_file) as cloud:
                points, colors, layout = cloud['points'], cloud['colors'], cloud['layout']
            if len(points):
                self.cloud_handle = self.server.scene.add_point_cloud('/dualmap/semantics', points=points,
                    colors=np.uint8(np.clip(colors, 0, 1) * 255), point_size=.012)
            if len(layout):
                self.layout_handle = self.server.scene.add_point_cloud('/dualmap/layout', points=layout,
                    colors=(170, 170, 170), point_size=.008)
            objects_file = map_dir / 'objects.json'
            if objects_file.exists():
                records=display_objects(json.loads(objects_file.read_text())['objects'])
                wanted={obj['uid'] for obj in records}
                for uid in list(self.object_labels):
                    if uid not in wanted:self.object_labels.pop(uid).remove()
                for obj in records:
                    uid=obj['uid'];position=label_position(obj)
                    if uid not in self.object_labels:
                        self.object_labels[uid]=self.server.scene.add_label('/dualmap/objects/'+uid,obj.get('display_name',obj['label']),
                            position=position,font_screen_scale=.9,depth_test=False,anchor='bottom-center')
                    else:
                        self.object_labels[uid].position=position
                        self.object_labels[uid].text=obj.get('display_name',obj['label'])
                (self.run/'physics-label-status.json').write_text(json.dumps(dict(map_id=map_dir.name,count=len(self.object_labels),uids=sorted(wanted))))
            self.cloud_mtime = cloud_file.stat().st_mtime
        self.objects.visible = self.show_labels.value
        if self.cloud_handle is not None:
            self.cloud_handle.visible = self.show_cloud.value
        if self.layout_handle is not None:
            self.layout_handle.visible = self.show_layout.value
