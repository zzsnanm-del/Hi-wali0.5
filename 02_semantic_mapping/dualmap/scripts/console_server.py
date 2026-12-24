"""Loopback-only three-view console and expiring teleoperation requests."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


def start_console(node,port=18882):
    html=Path('/task/web')/'index.html'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,data,kind):
            self.send_response(status);self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            try:self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_GET(self):
            path=urlparse(self.path).path
            if path=='/':return self.reply(200,html.read_bytes(),'text/html; charset=utf-8')
            if path=='/api/state':return self.reply(200,json.dumps(node.console_state(),ensure_ascii=False).encode(),'application/json')
            if path=='/camera.mjpg':
                self.send_response(200)
                self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control','no-store');self.end_headers()
                sequence=-1
                try:
                    while True:
                        with node.camera_condition:
                            node.camera_condition.wait_for(lambda:node.camera_frames!=sequence,timeout=2.)
                            sequence=node.camera_frames;data=node.camera_jpeg
                        if not data:continue
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data+b'\r\n')
                        self.wfile.flush()
                except (BrokenPipeError,ConnectionResetError,TimeoutError,OSError):pass
                return
            if path=='/camera.jpg':return self.reply(200,node.camera_jpeg,'image/jpeg')
            if path=='/instances.jpg':
                file=node.run/'instances.jpg'
                return self.reply(200,file.read_bytes() if file.exists() else node.camera_jpeg,'image/jpeg')
            self.reply(404,b'Not found','text/plain')
        def do_POST(self):
            origin=self.headers.get('Origin')
            if origin and urlparse(origin).netloc!=self.headers.get('Host'):
                return self.reply(403,b'Origin rejected','text/plain')
            if self.path not in ('/api/command','/api/map-settings'):return self.reply(404,b'Not found','text/plain')
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<2048:raise ValueError('Invalid request size')
                data=json.loads(self.rfile.read(size))
                if self.path=='/api/map-settings':
                    settings=node.set_map_settings(data)
                    return self.reply(200,json.dumps(settings,ensure_ascii=False).encode(),'application/json')
                command=data['command']
                if not isinstance(command,str):raise ValueError('Invalid command')
                if command not in ('stop','scan','pause','save','follow','reload','overlay:on','overlay:off') and not command.startswith(('query:','go:','drive:','new:','load:')):
                    raise ValueError('Unknown command')
                node.console_commands.put(command)
                self.reply(200,b'{"accepted":true}','application/json')
            except (ValueError,KeyError,TypeError) as exc:
                self.reply(400,json.dumps(dict(error=str(exc)),ensure_ascii=False).encode(),'application/json')
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.daemon_threads=True
    threading.Thread(target=server.serve_forever,name='three-view-console',daemon=True).start()
    return server
