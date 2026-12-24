"""Portable standalone entry point. No Isaac Lab or original authoring folder required."""
import argparse,json,os,sys,time
from pathlib import Path
from collections import deque

parser=argparse.ArgumentParser(description='Open the packaged 706 room in Isaac Sim 5.1.')
parser.add_argument('--package-root',type=Path,default=Path(__file__).resolve().parents[1])
parser.add_argument('--headless',action='store_true');parser.add_argument('--play',action='store_true')
parser.add_argument('--frames',type=int,default=0,help='Exit after this many update/physics frames; 0 keeps the GUI open.')
parser.add_argument('--gpu',type=int,default=0);parser.add_argument('--screenshot',type=Path)
parser.add_argument('--output-dir',type=Path,default=Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'706scenes'/'viewer')
args=parser.parse_args();sys.argv=[sys.argv[0]]
if args.headless and args.frames<=0:parser.error('Headless open requires --frames N; use validate for bounded physics/reset checks.')
from verify_package import verify
verify(args.package_root)
from isaacsim import SimulationApp
app=SimulationApp({'headless':args.headless,'width':1440,'height':900,'active_gpu':args.gpu,'multi_gpu':False})
exit_code=0
try:
    from room706 import Room706
    runtime=Room706(args.package_root,app,headless=args.headless);runtime.validate_asset();actions=deque();window=None;capture=None;status=None
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if not args.headless:
        import omni.ui as ui
        window=ui.Window(runtime.manifest['id']+' - '+runtime.manifest['version'],width=365,height=470)
        with window.frame:
            with ui.VStack(spacing=5):
                ui.Label('Isaac Sim / PhysX - live simulation')
                status=ui.Label('Paused / 0.000 s')
                counts=runtime.inventory['summary'];ui.Label(f"{counts['logical_objects']} objects / {counts['static_colliders']} fixed colliders / {counts['dynamic_bodies']} movable bodies")
                with ui.HStack(height=28):
                    for key,label in [('overview','Room'),('desks','Desks'),('cases','Cases')]:
                        ui.Button(label,clicked_fn=lambda k=key:actions.append(('camera',k)))
                ui.Button('Walls on / off (view only)',clicked_fn=lambda:actions.append(('walls',None)),height=28)
                with ui.HStack(height=30):
                    ui.Button('Play / Pause',clicked_fn=lambda:actions.append(('toggle',None)))
                    ui.Button('Reset objects + doors',clicked_fn=lambda:actions.append(('reset',None)))
                ui.Button('Lift cases 15 cm and drop',clicked_fn=lambda:actions.append(('drop',None)),height=30)
                ui.Button('Reload original scene',clicked_fn=lambda:actions.append(('reload',None)),height=30)
                if runtime.door_controller:
                    with ui.HStack(height=30):
                        ui.Button('Open doors',clicked_fn=lambda:actions.append(('doors_open',None)))
                        ui.Button('Close doors',clicked_fn=lambda:actions.append(('doors_close',None)))
                        ui.Button('Release hinges',clicked_fn=lambda:actions.append(('doors_release',None)))
                    ui.Button('Door wall camera',clicked_fn=lambda:actions.append(('camera','doors')),height=28)
                ui.Label('Surveyed desks: 140 x 74.5 x 80 cm')
                ui.Label('Door wall = South; Z up; meters')
                ui.Label('Estimated case masses: 5 / 3 / 6 kg')
                ui.Label('Mass and friction are estimates.',word_wrap=True)
                if runtime.door_controller:ui.Label('3 hinged leaves; estimated mass/thickness. Open/Close starts physical simulation.',word_wrap=True)
                ui.Label('Reset restores poses, velocities and clock. Reload also discards session edits.',word_wrap=True)
    if args.play:runtime.world.play()
    marker={'ready':True,'package_version':runtime.manifest['version'],'entrypoint':'scene.usdc','paused':not runtime.world.is_playing(),'headless':args.headless}
    (args.output_dir/'ready.json').write_text(json.dumps(marker,indent=2));print('706_PACKAGE_VIEWER_READY '+json.dumps(marker),flush=True)
    frame=0;need_reset=False
    while app.is_running() and (args.frames<=0 or frame<args.frames):
        while actions:
            action,value=actions.popleft()
            if action=='camera':runtime.camera(value)
            elif action=='walls':runtime.toggle_walls()
            elif action=='toggle':runtime.toggle();need_reset=False
            elif action=='reset':runtime.reset();need_reset=False
            elif action=='drop':runtime.drop();need_reset=False
            elif action=='reload':runtime.reload();need_reset=False
            elif action in ('doors_open','doors_close'):
                runtime.door_controller.command(1. if action=='doors_open' else 0.);runtime.world.play()
            elif action=='doors_release':runtime.door_controller.release();runtime.world.play()
        if runtime.world.is_stopped():need_reset=True
        if runtime.world.is_playing():
            if need_reset:runtime.reset();runtime.world.play();need_reset=False
            runtime.step(render=not args.headless)
        else:app.update()
        if status is not None:status.text=f"{'Playing' if runtime.world.is_playing() else 'Paused'} / {runtime.elapsed_time_s:.3f} s"
        frame+=1
        if args.screenshot and not args.headless and frame==20:
            from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
            args.screenshot.parent.mkdir(parents=True,exist_ok=True);capture=capture_viewport_to_file(get_active_viewport(),str(args.screenshot.resolve()))
        if not args.headless:time.sleep(.005)
except Exception:
    import traceback
    traceback.print_exc();exit_code=1
finally:
    app.close(wait_for_replicator=False)
sys.exit(exit_code)
