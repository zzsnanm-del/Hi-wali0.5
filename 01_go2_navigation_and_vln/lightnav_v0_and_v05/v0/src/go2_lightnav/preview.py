"""D435i acquisition and local GGUF inference, with no motion output."""
import argparse
import base64
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np

from .contract import decode_prediction

ROOT = Path(__file__).resolve().parents[2]


def atomic_bytes(path, content):
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_bytes(content)
    temporary.replace(path)


@dataclass
class Frame:
    seq: int
    wall: float
    mono: float
    jpeg: bytes


class State:
    def __init__(self, config, backend):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.frames = deque(maxlen=config['buffer_frames'])
        self.latest = None
        self.depth = None
        self.prediction_image = None
        self.result = None
        self.camera = {'state': 'starting'}
        self.backend = backend
        self.backend_state = 'disabled' if backend == 'none' else 'connecting'
        self.backend_error = None
        self.max_age = config['max_prediction_age_s']

    def status(self):
        with self.lock:
            age = time.time() - self.result['capture_wall'] if self.result else None
            return {
                'camera': self.camera.copy(), 'backend': self.backend,
                'backend_state': self.backend_state, 'backend_error': self.backend_error,
                'buffered_frames': len(self.frames),
                'latest_seq': self.latest.seq if self.latest else None,
                'frame_age_s': time.monotonic() - self.latest.mono if self.latest else None,
                'prediction': self.result, 'motion_enabled': False,
                'prediction_age_now_s': age,
                'prediction_stale_now': age is None or age > self.max_age,
            }


def camera_loop(state, config, results):
    import pyrealsense2 as rs

    started = False
    pipe = rs.pipeline()
    try:
        # The legacy one-shot probe opens this camera briefly. Let it finish first.
        import subprocess
        while not state.stop.is_set():
            p = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', 'lightnav-first-run.service'])
            if p.returncode != 0:
                break
            with state.lock:
                state.camera = {'state': 'waiting_for_edge_probe'}
            state.stop.wait(2.)
        if state.stop.is_set():
            return
        setup = rs.config()
        width, height = config['camera_width'], config['camera_height']
        setup.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 15)
        setup.enable_stream(rs.stream.depth, width, height, rs.format.z16, 15)
        profile = pipe.start(setup)
        started = True
        align = rs.align(rs.stream.color)
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        period = 1. / config['camera_fps']
        start = time.monotonic()
        previous = -1
        while not state.stop.is_set():
            raw = pipe.wait_for_frames(5000)
            mono = time.monotonic()
            seq = int((mono - start) / period)
            if seq <= previous:
                continue
            frames = align.process(raw)
            color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data()).astype(np.float32) * scale
            ok, encoded = cv2.imencode('.jpg', color, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                continue
            jpeg = encoded.tobytes()
            clipped = np.uint8(np.clip(depth / 4., 0, 1) * 255)
            depth_color = cv2.applyColorMap(255 - clipped, cv2.COLORMAP_TURBO)
            depth_color[depth <= 0] = 0
            ok, encoded_depth = cv2.imencode('.jpg', depth_color)
            if not ok:
                continue
            depth_jpeg = encoded_depth.tobytes()
            region = depth[int(height*.35):int(height*.8), int(width*.4):int(width*.6)]
            valid = region[(region > 0) & (region < 10)]
            wall = time.time()
            frame = Frame(seq, wall, mono, jpeg)
            meta = {
                'state': 'streaming', 'seq': seq, 'capture_wall': wall,
                'width': width, 'height': height, 'sample_fps': config['camera_fps'],
                'depth_aligned_to_color': True,
                'depth_center_p10_m': float(np.percentile(valid, 10)) if len(valid) else None,
                'color_intrinsics': {k: getattr(intr, k) for k in ['fx', 'fy', 'ppx', 'ppy']},
            }
            atomic_bytes(results / 'camera.jpg', jpeg)
            atomic_bytes(results / 'depth.jpg', depth_jpeg)
            atomic_bytes(results / 'camera.json', json.dumps(meta).encode())
            with state.lock:
                state.frames.append(frame)
                state.latest, state.depth, state.camera = frame, depth_jpeg, meta
            previous = seq
    except Exception as error:
        with state.lock:
            state.camera = {'state': 'error', 'error': str(error)}
        print('CAMERA_ERROR:', error, flush=True)
    finally:
        if started:
            pipe.stop()


def annotate(jpeg, result):
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    pointing = result.get('pointing') or {}
    for channel, color in [('apos', (0, 200, 255)), ('opos', (0, 255, 0))]:
        pixel = pointing.get(channel + '_px')
        if pixel is not None and pointing.get(channel + '_state') == 'point':
            size = pointing.get('frame_size', [image.shape[1], image.shape[0]])
            x, y = int(pixel[0] * image.shape[1] / size[0]), int(pixel[1] * image.shape[0] / size[1])
            cv2.drawMarker(image, (x, y), color, cv2.MARKER_CROSS, 25, 2)
            label = channel + (' (edge)' if pointing.get(channel + '_clamped') else '')
            cv2.putText(image, label, (max(0, x-15), max(22, y-12)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    cv2.rectangle(image, (0, 0), (image.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(image, 'Prediction frame #{}, NOT executed'.format(result['seq']), (8, 23),
                cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1)
    return cv2.imencode('.jpg', image)[1].tobytes()


def backend_loop(state, config, results):
    import urllib.request
    import sys
    sys.path.insert(0, str(ROOT / 'upstream' / 'src'))
    from lightnav.traj_vocab import load_rvq_bundle
    bundle = load_rvq_bundle(ROOT / 'legacy_probe/reference/action_tokenizer', horizon=10)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = urlparse(config['local_url'])
    if url.hostname not in ('127.0.0.1', 'localhost', '::1'):
        with state.lock:
            state.backend_state, state.backend_error = 'error', 'Local inference requires a loopback URL'
        return
    last_seq = None
    while not state.stop.is_set():
        with state.lock:
            frame = state.latest
        if frame is None or frame.seq == last_seq:
            state.stop.wait(.05)
            continue
        try:
            image = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
            small = cv2.resize(image, (448, 256), interpolation=cv2.INTER_AREA)
            image64 = base64.b64encode(cv2.imencode('.jpg', small)[1]).decode()
            head = ('You are a mobile robot. You are given visual observations over time, '
                    'ordered from earliest to most recent: <0.0 seconds>')
            tail = ('. Your assigned task is: <navigation_task>' + config['instruction'] +
                    '</navigation_task>. You may be at the beginning, middle, or end of the task. '
                    'Predict your future trajectory as a sequence of coarse-to-fine trajectory tokens. ')
            body = {
                'messages': [{'role': 'user', 'content': [
                    {'type': 'text', 'text': head},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + image64}},
                    {'type': 'text', 'text': tail}]}],
                'max_tokens': 12, 'temperature': 0, 'stream': False,
                'cache_prompt': True, 'reasoning_format': 'none',
            }
            request = urllib.request.Request(config['local_url'], data=json.dumps(body).encode(),
                                             headers={'Content-Type': 'application/json'})
            started = time.monotonic()
            with opener.open(request, timeout=config['request_timeout_s']) as response:
                reply = json.load(response)
            text = reply['choices'][0]['message']['content']
            try:
                result = decode_prediction(text, bundle, image.shape[1], image.shape[0])
            except ValueError:
                atomic_bytes(results / 'invalid-response.json', json.dumps(reply, ensure_ascii=False).encode())
                raise
            result.update(seq=frame.seq, capture_wall=frame.wall, received_wall=time.time(),
                          age_at_receipt_s=time.monotonic()-frame.mono,
                          inference_elapsed_s=time.monotonic()-started,
                          backend='jetson_local_gguf', input_mode='single_frame_adapter',
                          full_temporal_adapter_ready=False, motion_enabled=False,
                          fresh_at_receipt=time.monotonic()-frame.mono <= config['max_prediction_age_s'],
                          server_timings=reply.get('timings'),
                          execution_blocked_reason='full_video_adapter_and_motion_integration_pending')
            annotated = annotate(frame.jpeg, result)
            record = json.dumps(result, ensure_ascii=False, allow_nan=False)
            atomic_bytes(results / 'latest.json', record.encode())
            atomic_bytes(results / 'prediction.jpg', annotated)
            with (results / 'predictions.jsonl').open('a') as log:
                log.write(record + '\n')
            with state.lock:
                state.result, state.prediction_image = result, annotated
                state.backend_state, state.backend_error = 'predicting', None
            last_seq = frame.seq
        except Exception as error:
            with state.lock:
                state.backend_state, state.backend_error = 'error', str(error)
            print('LOCAL_INFERENCE_ERROR:', error, flush=True)
            state.stop.wait(2.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/project.json'))
    parser.add_argument('--backend', choices=['none', 'local'], default='local')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if config.get('motion_enabled') is not False:
        raise SystemExit('This preview has no motion backend; motion_enabled must be false')
    if not 0 < config['camera_fps'] <= 15 or not 2 <= config['buffer_frames'] <= 256:
        raise SystemExit('Invalid acquisition configuration')
    results = ROOT / 'results'
    results.mkdir(exist_ok=True)
    state = State(config, args.backend)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path
            content_type, payload = 'application/json; charset=utf-8', None
            if path == '/':
                content_type, payload = 'text/html; charset=utf-8', (ROOT / 'web/index.html').read_bytes()
            elif path == '/api/status':
                payload = json.dumps(state.status(), ensure_ascii=False, allow_nan=False).encode()
            elif path in ['/frame.jpg', '/depth.jpg', '/prediction.jpg']:
                content_type = 'image/jpeg'
                with state.lock:
                    if path == '/frame.jpg':
                        payload = state.latest.jpeg if state.latest else None
                    elif path == '/depth.jpg':
                        payload = state.depth
                    else:
                        payload = state.prediction_image
                if payload is None:
                    self.send_error(503, 'Frame not ready')
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer((config['http_host'], config['http_port']), Handler)
    server.timeout = .5
    server.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: state.stop.set())
    signal.signal(signal.SIGINT, lambda *_: state.stop.set())
    workers = [threading.Thread(target=camera_loop, args=(state, config, results), daemon=True)]
    if args.backend == 'local':
        workers.append(threading.Thread(target=backend_loop, args=(state, config, results), daemon=True))
    for worker in workers:
        worker.start()
    print('READ_ONLY_PREVIEW_PORT={}; MOTION_ENABLED=false'.format(config['http_port']), flush=True)
    try:
        while not state.stop.is_set():
            server.handle_request()
    finally:
        state.stop.set()
        server.server_close()
        for worker in workers:
            worker.join(timeout=6)


if __name__ == '__main__':
    main()
