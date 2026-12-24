"""Blender sidebar controls. Run explicitly with --python; no auto-run preference changes."""
import bpy,json,math,sys,time
from pathlib import Path
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from door_geometry import leaf_center_world
_SYNC=False
_STARTED=False
_FINISHED=False
_PLAY_STARTED_TIME=0.0

def demo_scene():return bpy.data.scenes.get('706_Door_Demo')

def apply_angles(self,context):
    if _SYNC or not self.get('door_demo_scene'):return
    if context.screen and context.screen.is_animation_playing:
        bpy.ops.screen.animation_cancel(restore_frame=False)
    config=json.loads(self['door_config_json'])
    for leaf in config['leaves']:
        ob=bpy.data.objects.get('DEMO_'+leaf['id'])
        angle=self.doors_single_angle if leaf['opening_id']=='SINGLE' else self.doors_double_angle
        center,rotation=leaf_center_world(leaf,angle);ob.location=center;ob.rotation_euler=(0.,0.,rotation)

class DOORS706_OT_pose(bpy.types.Operator):
    bl_idname='doors706.pose';bl_label='Set door opening'
    opening:bpy.props.FloatProperty(default=90.)
    def execute(self,context):
        context.window.scene=demo_scene();context.scene.doors_single_angle=self.opening;context.scene.doors_double_angle=self.opening;return {'FINISHED'}

class DOORS706_OT_play(bpy.types.Operator):
    bl_idname='doors706.play_once';bl_label='Play opening demonstration once'
    def execute(self,context):
        global _STARTED,_FINISHED,_PLAY_STARTED_TIME
        context.window.scene=demo_scene();context.scene.frame_set(1);_STARTED=True;_FINISHED=False;_PLAY_STARTED_TIME=time.monotonic()
        if not context.screen.is_animation_playing:bpy.ops.screen.animation_play()
        return {'FINISHED'}

class DOORS706_OT_scene(bpy.types.Operator):
    bl_idname='doors706.switch_scene';bl_label='Switch preview / physics scene'
    physical:bpy.props.BoolProperty(default=False)
    def execute(self,context):
        demo=demo_scene()
        if context.screen.is_animation_playing:bpy.ops.screen.animation_cancel(restore_frame=False)
        context.window.scene=bpy.data.scenes[demo['physical_scene_name']] if self.physical else demo
        return {'FINISHED'}

class DOORS706_PT_panel(bpy.types.Panel):
    bl_label='706 Hinged Doors';bl_idname='DOORS706_PT_panel';bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='706 Doors'
    def draw(self,context):
        layout=self.layout;layout.label(text='Single opening: 0.975 m');layout.label(text='Double opening: 1.680 m')
        if context.scene.get('door_demo_scene'):
            layout.label(text='Animation preview / inward opening')
            layout.prop(context.scene,'doors_single_angle',text='Single / deg');layout.prop(context.scene,'doors_double_angle',text='Double / deg')
            row=layout.row();row.operator('doors706.pose',text='Open 90 deg').opening=90.;row.operator('doors706.pose',text='Close').opening=0.
            layout.operator('doors706.play_once',text='Play one opening / closing cycle')
            layout.operator('doors706.switch_scene',text='View physical hinge scene').physical=True
        else:
            layout.label(text='Dynamic leaves + Bullet hinges')
            layout.label(text='Stops: double 90 / single 100 deg')
            layout.operator('doors706.switch_scene',text='Go to opening preview').physical=False
        layout.separator();layout.label(text='Mass / thickness / handing estimated.')

CLASSES=[DOORS706_OT_pose,DOORS706_OT_play,DOORS706_OT_scene,DOORS706_PT_panel]
for cls in CLASSES:
    old=getattr(bpy.types,cls.__name__,None)
    if old:
        try:bpy.utils.unregister_class(old)
        except RuntimeError:pass
    bpy.utils.register_class(cls)
bpy.types.Scene.doors_single_angle=bpy.props.FloatProperty(name='Single door',min=0.,max=100.,default=0.,update=apply_angles)
bpy.types.Scene.doors_double_angle=bpy.props.FloatProperty(name='Double door',min=0.,max=90.,default=0.,update=apply_angles)

def monitor():
    global _SYNC,_FINISHED
    scene=demo_scene()
    if not scene:return None
    for window in bpy.context.window_manager.windows:
        if window.scene!=scene:continue
        area=next((a for a in window.screen.areas if a.type=='VIEW_3D'),None)
        if not area:continue
        with bpy.context.temp_override(window=window,area=area):
            if _STARTED and not _FINISHED and (scene.frame_current>=239 or time.monotonic()-_PLAY_STARTED_TIME>11.0):
                if window.screen.is_animation_playing:bpy.ops.screen.animation_cancel(restore_frame=False)
                scene.frame_set(144);_FINISHED=True
                marker=Path(__file__).resolve().parents[1]/'reports/blender_demo_finished.json'
                marker.write_text(json.dumps({'finished':True,'displayed_scene':scene.name,'final_frame':144,'mode':'keyframed preview, not force-driven playback'},indent=2)+'\n')
            if window.screen.is_animation_playing or _FINISHED:
                _SYNC=True
                single=bpy.data.objects['DEMO_DOOR_SINGLE_LEAF'];left=bpy.data.objects['DEMO_DOOR_DOUBLE_LEFT_LEAF']
                scene.doors_single_angle=abs(math.degrees(single.rotation_euler.z));scene.doors_double_angle=abs(math.degrees(left.rotation_euler.z));_SYNC=False
        area.tag_redraw()
    return .1
bpy.app.timers.register(monitor,first_interval=1.)

def start():
    scene=demo_scene()
    for window in bpy.context.window_manager.windows:
        window.scene=scene
        area=next((a for a in window.screen.areas if a.type=='VIEW_3D'),None)
        if area:
            with bpy.context.temp_override(window=window,area=area):bpy.ops.doors706.play_once()
            return None
    return 1.
if '--demo-once' in sys.argv:bpy.app.timers.register(start,first_interval=4.)
print('706_DOOR_CONTROLS_READY',flush=True)
