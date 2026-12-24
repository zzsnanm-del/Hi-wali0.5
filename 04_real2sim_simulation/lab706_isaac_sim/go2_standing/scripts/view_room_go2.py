"""Inspect the 706 room with the user's Go2 URDF through Isaac Lab.

The free-floating robot uses bounded joint PD drives, gravity and contact.
No locomotion policy or kinematic root-position controller is used.
"""
import argparse
import hashlib
import json
import math
import sys
import time
import traceback
import threading
import os
from collections import deque
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--room-root', type=Path, default=ROOT.parent)
parser.add_argument('--robot-usd', type=Path, default=ROOT / 'assets/go2/usd/go2.usd')
parser.add_argument('--output-dir', type=Path, default=ROOT / 'reports')
parser.add_argument('--validate', action='store_true')
parser.add_argument('--frames', type=int, default=0)
parser.add_argument('--web-port', type=int, default=18884)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.headless and not args.validate and args.frames <= 0:
    parser.error('Headless use requires --validate or bounded --frames.')
launcher = AppLauncher(args)
app = launcher.app

import numpy as np
import torch
import omni.timeline
import omni.usd
from pxr import Sdf, UsdGeom, UsdLux, UsdPhysics, PhysxSchema
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaacsim.core.utils.viewports import set_camera_view

args.output_dir.mkdir(parents=True, exist_ok=True)
result = {'passed': False, 'mode': 'Isaac Lab / user URDF / free-floating PD stance',
          'walking_policy_loaded': False, 'source_robot': 'GO2_URDF/urdf/go2_description.urdf'}
exit_code = 1
try:
    sys.path.insert(0, str(args.room_root / 'scripts'))
    from verify_package import verify
    result['room_integrity_before'] = verify(args.room_root)
    source = args.room_root / 'scene.usdc'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    context = omni.usd.get_context()
    assert context.open_stage(str(source.resolve()))
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    for _ in range(3):
        app.update()
    # Replace the exported black environment texture in this runtime session only.
    for prim in stage.Traverse():
        if prim.IsA(UsdLux.DomeLight):
            light = UsdLux.DomeLight(prim)
            light.CreateTextureFileAttr(Sdf.AssetPath(''))
            light.CreateIntensityAttr(700.0)
            light.CreateColorAttr((1.0, 1.0, 1.0))
            light.CreateExposureAttr(0.0)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        dt=0.005, render_interval=4, device=args.device,
        physics_prim_path='/PhysicsScene', enable_scene_query_support=True, gravity=(0.0, 0.0, -9.81)))
    robot = Articulation(ArticulationCfg(
        prim_path='/World/Go2',
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(args.robot_usd.resolve()), activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8,
                solver_velocity_iteration_count=4)),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.45),
            joint_pos={'.*L_hip_joint': 0.1, '.*R_hip_joint': -0.1,
                       '.*_thigh_joint': 0.75,
                       '.*_calf_joint': -1.5}, joint_vel={'.*': 0.0}),
        actuators={'legs': ImplicitActuatorCfg(
            joint_names_expr=['.*_joint'],
            effort_limit_sim={'.*_calf_joint': 45.43, '.*_(hip|thigh)_joint': 23.7},
            velocity_limit_sim={'.*_calf_joint': 15.7, '.*_(hip|thigh)_joint': 30.1},
            stiffness=40.0, damping=2.0)},
        soft_joint_pos_limit_factor=0.95))
    # Also explicitly filter pairs for preserved fixed foot/head links.
    robot_bodies = [p for p in stage.Traverse() if str(p.GetPath()).startswith('/World/Go2/') and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    result['authored_self_collision_flags'] = [(str(p.GetPath()), p.GetAttribute('physxArticulation:enabledSelfCollisions').Get()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    for body in robot_bodies:
        UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel().SetTargets([p.GetPath() for p in robot_bodies if p != body])
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith('/World/Go2/') and prim.HasAPI(UsdPhysics.CollisionAPI):
            api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            api.CreateContactOffsetAttr(0.005)
            api.CreateRestOffsetAttr(0.0)
    contacts = ContactSensor(ContactSensorCfg(
        prim_path='/World/Go2/.*_foot', update_period=0.0, history_length=1))
    initial = json.loads((args.room_root / 'config/initial_state.json').read_text())['objects']
    cases = {d['id']: RigidObject(RigidObjectCfg(prim_path=d['prim_path'], spawn=None,
             init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(d['position_m']), rot=tuple(d['orientation_wxyz']))))
             for d in initial}
    sim.reset()
    dt = sim.get_physics_dt()
    timeline = omni.timeline.get_timeline_interface()

    def reset_robot(lift=0.0):
        if sim.is_stopped():
            sim.reset()
        root = robot.data.default_root_state.clone()
        root[:, 2] += lift
        robot.write_root_pose_to_sim(root[:, :7])
        robot.write_root_velocity_to_sim(root[:, 7:])
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),
                                       robot.data.default_joint_vel.clone())
        robot.reset()
        robot.set_joint_position_target(robot.data.default_joint_pos)
        robot.write_data_to_sim()
        for d in initial:
            obj = cases[d['id']]
            state = torch.tensor([[*d['position_m'], *d['orientation_wxyz'], 0., 0., 0., 0., 0., 0.]], device=sim.device)
            obj.write_root_pose_to_sim(state[:, :7])
            obj.write_root_velocity_to_sim(state[:, 7:])
            obj.reset()
        contacts.reset()

    def step(render=False):
        robot.set_joint_position_target(robot.data.default_joint_pos)
        robot.write_data_to_sim()
        sim.step(render=render)
        robot.update(dt)
        contacts.update(dt)
        for obj in cases.values():
            obj.update(dt)

    def state():
        pose = robot.data.root_state_w[0].detach().cpu().tolist()
        forces = contacts.data.net_forces_w[0].detach().cpu().numpy()
        tilt = math.degrees(math.acos(max(-1.0, min(1.0,
                   1.0 - 2.0 * (pose[4] ** 2 + pose[5] ** 2)))))
        return {'root_position_m': pose[:3], 'orientation_wxyz': pose[3:7],
                'linear_velocity_m_s': pose[7:10], 'tilt_degrees': tilt,
                'foot_names': contacts.body_names, 'foot_force_z_n': forces[:, 2].tolist(),
                'total_normal_force_n': float(forces[:, 2].sum()),
                'joint_positions_rad': robot.data.joint_pos[0].detach().cpu().tolist()}

    def camera(name):
        eyes = {'room': ([10.0, -13.0, 14.0], [-0.1, -0.5, 0.8]),
                'robot': ([2.4, -2.2, 1.45], [0.5, 0.0, 0.22]),
                'room_robot': ([6.8, -8.0, 6.7], [-0.5, -0.2, 0.55])}
        eye, target = eyes[name]
        set_camera_view(eye=np.array(eye), target=np.array(target))

    assert robot.num_joints == 12, robot.joint_names
    assert contacts.num_bodies == 4, contacts.body_names
    result['joint_names'] = robot.joint_names
    result['body_names'] = robot.body_names
    result['total_robot_mass_kg'] = float(robot.root_physx_view.get_masses().sum().item())
    reset_robot()
    result['trajectory'] = []
    for tick in range(1000):
        step(render=False)
        if tick in [0, 9, 19, 39, 59, 99, 199, 399, 999]:
            sample = state()
            sample['step'] = tick + 1
            sample['foot_positions_m'] = robot.data.body_pos_w[0, [robot.body_names.index(n) for n in contacts.body_names]].detach().cpu().tolist()
            result['trajectory'].append(sample)
    result['settled_state'] = state()
    result['standing_verified'] = bool(0.23 < result['settled_state']['root_position_m'][2] < 0.45 and result['settled_state']['tilt_degrees'] < 15. and sum(f > 1. for f in result['settled_state']['foot_force_z_n']) == 4)
    if args.validate:
        st = result['settled_state']
        expected_force = result['total_robot_mass_kg'] * 9.81
        assert 0.23 < st['root_position_m'][2] < 0.45, st
        assert st['tilt_degrees'] < 15.0, st
        assert np.linalg.norm(st['linear_velocity_m_s']) < 0.1, st
        assert len([f for f in st['foot_force_z_n'] if f > 1.0]) == 4, st
        assert abs(st['total_normal_force_n'] / expected_force - 1.0) < 0.25, st
        reset_robot()
        assert torch.allclose(robot.data.joint_pos, robot.data.default_joint_pos, atol=1e-5)
        for _ in range(1000):
            step(render=False)
        result['after_reset_state'] = state()
        assert np.max(np.abs(np.array(result['after_reset_state']['root_position_m'])
                             - np.array(st['root_position_m']))) < 0.02
        result['physics_steps'] = 2000
        result['simulated_time_s'] = 10.0
    timeline.pause()
    result['case_positions_m'] = {}
    for d in initial:
        actual = cases[d['id']].data.root_pos_w[0].detach().cpu().numpy()
        result['case_positions_m'][d['id']] = actual.tolist()
        assert np.max(np.abs(actual - np.array(d['position_m']))) < 0.015, (d['id'], actual)
    result['room_integrity_after'] = verify(args.room_root)
    assert source_hash == hashlib.sha256(source.read_bytes()).hexdigest()
    result.update(passed=True, gravity_enabled=True, fixed_base=False,
                  physics_device=args.device, room_source_unchanged=True)
    (args.output_dir / 'go2_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print('706_LAB_GO2_READY ' + json.dumps({k: result[k] for k in ['passed', 'standing_verified', 'total_robot_mass_kg', 'physics_device', 'walking_policy_loaded']}), flush=True)

    if not args.headless:
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file
        actions = deque()
        from live_view import start_server
        live_status = {}
        server = start_server(args.web_port, args.output_dir / 'current.png', actions, live_status)
        last_live_capture = 0.0
        live_capture = None
        window = ui.Window('706 / Isaac Lab / Go2', width=370, height=340)
        with window.frame:
            with ui.VStack(spacing=5):
                ui.Label('User Go2 URDF / 12 active joints')
                ui.Label('Free base + gravity + foot contact')
                ui.Label('PD stance only / no walking policy')
                with ui.HStack(height=30):
                    for key, label in [('room', 'Room'), ('room_robot', 'Room + Go2'), ('robot', 'Go2 close-up')]:
                        ui.Button(label, clicked_fn=lambda k=key: actions.append(('camera', k)))
                with ui.HStack(height=30):
                    ui.Button('Play / Pause', clicked_fn=lambda: actions.append(('toggle', None)))
                    ui.Button('Reset Go2 + cases', clicked_fn=lambda: actions.append(('reset', None)))
                ui.Button('Lift Go2 5 cm and drop', height=30,
                          clicked_fn=lambda: actions.append(('drop', None)))
                ui.Button('Walls visible / hidden (view only)', height=30,
                          clicked_fn=lambda: actions.append(('walls', None)))
                status = ui.Label('', word_wrap=True)
                ui.Label('Scene geometry, masses and friction remain as packaged.', word_wrap=True)
        camera('robot')
        frame = 0
        capture = None
        restart_needed = False
        while app.is_running() and (args.frames <= 0 or frame < args.frames):
            while actions:
                action, value = actions.popleft()
                if action == 'camera':
                    camera(value)
                elif action == 'toggle':
                    if timeline.is_playing():
                        timeline.pause()
                    else:
                        if sim.is_stopped():
                            reset_robot()
                        timeline.play()
                elif action in ('reset', 'drop'):
                    reset_robot(0.05 if action == 'drop' else 0.0)
                    if action == 'drop':
                        timeline.play()
                    else:
                        timeline.pause()
                elif action == 'walls':
                    for prim in stage.Traverse():
                        if prim.IsA(UsdGeom.Mesh) and prim.GetCustomDataByKey('semantic_class') == 'wall':
                            image = UsdGeom.Imageable(prim)
                            value = image.GetVisibilityAttr().Get()
                            image.CreateVisibilityAttr().Set('inherited' if value == 'invisible' else 'invisible')
            if sim.is_stopped():
                restart_needed = True
            if timeline.is_playing():
                if restart_needed:
                    reset_robot()
                    timeline.play()
                    restart_needed = False
                step(render=True)
            else:
                app.update()
            if frame % 10 == 0:
                st = state()
                live_status.update(playing=timeline.is_playing(), height_m=st['root_position_m'][2], tilt_degrees=st['tilt_degrees'], normal_force_n=st['total_normal_force_n'], standing_verified=result['standing_verified'])
                status.text = (f"{'Playing' if timeline.is_playing() else 'Paused'} / "
                               f"base Z {st['root_position_m'][2]:.3f} m\n"
                               f"Feet total Fz {st['total_normal_force_n']:.1f} N")
            if time.monotonic() - last_live_capture > 1.5:
                live_capture = capture_viewport_to_file(get_active_viewport(), str((args.output_dir / 'current.png').resolve()))
                last_live_capture = time.monotonic()
            frame += 1
            if frame in (40, 80):
                capture = capture_viewport_to_file(get_active_viewport(),
                          str((args.output_dir / ('go2_closeup.png' if frame == 40 else 'room_go2.png')).resolve()))
            if frame == 45:
                camera('room_robot')
            if frame == 100:
                camera('robot')
                (args.output_dir / 'viewer_ready.json').write_text(json.dumps(
                    {'ready': True, 'engine': 'Isaac Lab', 'robot': 'user Go2 URDF',
                     'paused': not timeline.is_playing(), 'display': ':0'}, indent=2))
                print('706_LAB_GUI_READY', flush=True)
            time.sleep(0.01)
    exit_code = 0
except Exception:
    result['error'] = traceback.format_exc()
    (args.output_dir / 'go2_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result['error'], flush=True)
finally:
    # Bound native Kit/CUDA shutdown so a closed viewer cannot remain orphaned.
    def shutdown_timeout():
        print('Kit shutdown exceeded 15 seconds; exiting with the recorded result.', flush=True)
        os._exit(exit_code)
    watchdog = threading.Timer(15.0, shutdown_timeout)
    watchdog.daemon = True
    watchdog.start()
    try:
        if 'server' in globals():
            server.shutdown()
            server.server_close()
        if 'sim' in globals():
            sim.stop()
        app.close(wait_for_replicator=False)
    finally:
        watchdog.cancel()
sys.exit(exit_code)
