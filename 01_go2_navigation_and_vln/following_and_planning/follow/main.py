"""Shared RGB-D + persistent SCAN planner/controller + Go2 motion gate on loopback WebSocket."""
import json
import time
from collections import deque
from threading import Event, Lock, Thread

import preview

active, stopping, force_replan = Event(), Event(), Event()
commands = deque(maxlen=8)
latest = motor = None
session = 0

scan_lock = Lock()
cloud_msg = None
route_msg = None
hold_msg = None
goal_msg = None


def on_scan(data):
    global cloud_msg, route_msg, hold_msg, goal_msg
    import numpy as np
    if 'cmd' in data:
        if motor is not None:
            vx, vy, wz = data['cmd']
            motor.update_scan_cmd(vx, vy, wz)
        return
    with scan_lock:
        if 'cloud' in data:
            cloud_msg = (data['stamp'], json.dumps(data))
        elif 'hold' in data:
            hold_msg = data['hold']
            route_msg = goal_msg = None
            motor.update_scan_cmd(0.0, 0.0, 0.0)
        elif 'goal_update' in data:
            route_msg = None
            goal_msg = data['goal_update']
            hold_msg = None
        elif 'path' in data:
            path = np.asarray(data['path'], dtype=float)[:, :2]
            length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0
            gap = float(np.linalg.norm(path[-1] - data['goal'])) if len(path) else 0.0
            goal_msg = data['goal']
            hold_msg = None
            route_msg = dict(
                stamp=data['stamp'],
                target=data['goal'],
                path=path.round(3).tolist(),
                length=round(length, 2),
                gap=round(gap, 2),
            )


def reset_plan_state(clear_cloud=False):
    global cloud_msg, route_msg, hold_msg, goal_msg
    with scan_lock:
        if clear_cloud:
            cloud_msg = None
        route_msg = None
        hold_msg = None
        goal_msg = None
    if motor is not None:
        motor.update_scan_cmd(0.0, 0.0, 0.0)


def stream(model, send_goal):
    global latest
    import cv2
    import numpy as np
    from footprint import frames

    generation = session
    meta = None
    last_video = 0.0
    last_body = None
    last_body_t = 0.0
    identity = None

    def running():
        return active.is_set() and not stopping.is_set() and session == generation

    def video(color):
        global latest
        nonlocal last_video
        stamp = color.get_timestamp() / 1000.0
        if not running() or meta is None or 0.0 <= stamp - last_video < 0.055:
            return
        last_video = stamp
        status, points = meta
        age = stamp - status['stamp']
        if not -0.1 <= age <= 2.0:
            return
        f = dict(status, video_frame=color.get_frame_number(), lag_ms=round(max(0.0, age) * 1000))
        if motor is not None:
            f['motion'] = motor.snapshot()
        image = np.asanyarray(color.get_data())
        jpg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
        if running():
            latest = (json.dumps(f, allow_nan=False), jpg.tobytes(), points)

    reset_plan_state()
    send_goal(None)

    for _, f in frames(model, running, commands, video):
        if not running():
            break
        now = time.time()

        if f['body'] is not None:
            last_body, last_body_t = f['body'], now
        elif last_body is not None and (now - last_body_t) <= 1.5:
            f['body'] = last_body

        cur_anchor = model.target.anchor
        if cur_anchor is not identity:
            identity = cur_anchor
            reset_plan_state()
            send_goal(None)

        if f['live'] and f['goal'] is not None:
            need_force = force_replan.is_set()
            if need_force:
                force_replan.clear()
            send_goal({'target': list(f['goal']), 'force': need_force})
        else:
            reset_plan_state()
            send_goal(None)

        with scan_lock:
            points = cloud_msg
            route = route_msg
            hold = hold_msg
            active_goal = goal_msg

        if motor is not None:
            goal_xy = (f['goal'][1], f['goal'][2]) if f['goal'] is not None else None
            motor.update_target(f['live'], f['body'], goal_xy, hold)
            f['motion'] = motor.snapshot()

        if points and (now - points[0]) > 3.0:
            points = None

        f['now'] = now
        f['cloud_stamp'] = points[0] if points else None
        if f['live'] and f['goal'] is not None:
            f['plan'] = dict(
                hold=hold,
                goal=active_goal,
                route=route if (route and hold != 'near') else None,
            )
        else:
            f['plan'] = None
        meta = (f, points)


def worker():
    global latest
    from footprint import load_model
    from scan_bridge import open_scan

    active.wait()
    if stopping.is_set():
        return
    model = load_model()
    print('Shared recognizer ready')
    with open_scan(on_scan) as send_goal:
        print('Main SCAN stack bridge ready')
        while not stopping.is_set():
            active.wait()
            if stopping.is_set():
                break
            try:
                if active.is_set():
                    stream(model, send_goal)
                latest = None
            except Exception as exc:
                if motor is not None:
                    motor.emergency_stop('预览异常，已自动停车')
                print('Preview:', repr(exc))
                latest = (json.dumps({'error': str(exc)}), None, None)
                stopping.wait(1.5)


def command(value):
    if value == 'move_on':
        if motor.set_enabled(True):
            force_replan.set()
    elif value == 'move_off':
        motor.set_enabled(False)
    elif value in ('hand', 'clear') or value.isdecimal():
        motor.set_enabled(False)
        commands.append(int(value) if value.isdecimal() else value)


def disconnect():
    global latest, session
    motor.emergency_stop()
    active.clear()
    session += 1
    latest = None
    commands.clear()
    force_replan.clear()
    reset_plan_state(clear_cloud=True)


def main():
    global motor
    import rclpy
    from motion import MotionGate

    rclpy.init(args=[])
    motor = MotionGate()
    thread = Thread(target=worker)
    thread.start()
    try:
        preview.serve(lambda: latest, command, active.set, disconnect)
    finally:
        stopping.set()
        active.set()
        motor.close()
        thread.join()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
