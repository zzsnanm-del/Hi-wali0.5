"""Loopback-only viewport viewer; actions are queued for the simulation thread."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HTML = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>706 · Isaac Lab · Go2</title><style>
body{margin:0;background:#131820;color:#e6edf6;font:15px system-ui}header{padding:16px 22px;border-bottom:1px solid #354050}h1{font-size:22px;margin:0 0 6px}.note{color:#aebcd0}main{max-width:1450px;margin:auto;padding:16px}nav{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}button{border:1px solid #516276;background:#253245;color:#fff;border-radius:7px;padding:10px 14px;cursor:pointer}button:hover{background:#3a506c}img{width:100%;background:#090d13;border:1px solid #354050;border-radius:8px;min-height:200px}#status{padding:12px 0;white-space:pre-wrap;font-variant-numeric:tabular-nums}.badge{color:#77dfb4}small{color:#aebcd0}</style>
<header><h1>706 房间 · Isaac Lab · Go2</h1><div class="note">服务器实时物理仿真画面，约每 1.5 秒刷新。Go2 来自你的本机 URDF；使用关节 PD 姿态控制，未加载行走策略。</div></header><main><nav>
<button onclick="act('camera','room')">房间全景</button><button onclick="act('camera','room_robot')">房间与 Go2</button><button onclick="act('camera','robot')">Go2 近景</button><button onclick="act('toggle')">播放 / 暂停</button><button onclick="act('reset')">复位 Go2 与箱子</button><button onclick="act('drop')">抬高 Go2 5 cm 后落下</button><button onclick="act('walls')">显示 / 隐藏墙体</button></nav>
<div id="status">等待仿真画面…</div><img id="view" alt="Isaac Lab 实时视口"><p><small>播放后由物理引擎推进；暂停时画面仍可切换相机。隐藏墙体只影响显示，碰撞保持启用。</small></p></main><script>
async function act(action,value=null){await fetch('/action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,value})})}
async function refresh(){document.getElementById('view').src='/preview.png?t='+Date.now();try{const s=await(await fetch('/status')).json();document.getElementById('status').textContent=(s.playing?'运行中':'已暂停')+' · 机身高度 '+Number(s.height_m||0).toFixed(3)+' m · 倾角 '+Number(s.tilt_degrees||0).toFixed(1)+'° · 四足合力 '+Number(s.normal_force_n||0).toFixed(1)+' N'+(s.standing_verified?' · 初始站立验证已通过':' · 当前站姿尚未验证');}catch(e){document.getElementById('status').textContent='仿真连接未就绪或已关闭';}}
refresh();setInterval(refresh,1500);</script></html>'''

def start_server(port, image_path, actions, status):
    image_path = Path(image_path)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def send(self, data, content_type='application/json', status_code=200):
            self.send_response(status_code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def do_GET(self):
            route = urlsplit(self.path).path
            if route == '/':
                self.send(HTML.encode(), 'text/html; charset=utf-8')
            elif route == '/preview.png':
                try:
                    self.send(image_path.read_bytes(), 'image/png')
                except OSError:
                    self.send(b'Waiting for renderer', 'text/plain', 503)
            elif route == '/status':
                self.send(json.dumps(dict(status)).encode())
            else:
                self.send(b'Not found', 'text/plain', 404)
        def do_POST(self):
            host = self.headers.get('Host', '')
            origin = self.headers.get('Origin')
            if host not in {f'127.0.0.1:{port}', f'localhost:{port}'} or (origin and origin != f'http://{host}'):
                self.send(b'Forbidden origin', 'text/plain', 403)
                return
            if self.path != '/action':
                self.send(b'Not found', 'text/plain', 404)
                return
            try:
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size <= 512:
                    raise ValueError('Invalid request size')
                item = json.loads(self.rfile.read(size))
                action, value = item['action'], item.get('value')
                if action not in ('camera', 'toggle', 'reset', 'drop', 'walls'):
                    raise ValueError('Unsupported action')
                if action == 'camera' and value not in ('room', 'room_robot', 'robot'):
                    raise ValueError('Unsupported camera')
                actions.append((action, value))
                self.send(b'{"queued":true}')
            except (ValueError, KeyError, TypeError):
                self.send(b'Invalid request', 'text/plain', 400)
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
