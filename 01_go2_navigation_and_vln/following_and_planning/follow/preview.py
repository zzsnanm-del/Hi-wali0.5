"""Loopback HTTP and WebSocket transport. No ROS, vision or actuator imports."""
import asyncio
import os
import socket
from pathlib import Path

from aiohttp import web


def serve(read_frame, on_command, on_connect, on_disconnect):
    activated = os.getenv('LISTEN_FDS') == '1'
    clients = set()
    idle = None

    async def connect(request):
        nonlocal idle
        origin = request.headers.get('Origin')
        if origin and origin not in ('http://127.0.0.1:8786', 'http://localhost:8786'):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=128)
        await ws.prepare(request)
        if idle:
            idle.cancel()
        clients.add(ws)
        on_connect()
        last = cloud_stamp = None
        try:
            async for msg in ws:
                if msg.type != web.WSMsgType.TEXT:
                    break
                if msg.data != 'next':
                    on_command(msg.data)
                else:
                    for _ in range(100):
                        if read_frame() is not None and read_frame() is not last:
                            break
                        await asyncio.sleep(0.01)
                    current = read_frame()
                    if current is None or (current is last and current[1]):
                        await ws.send_json({'waiting': True})
                    else:
                        last = current
                        meta, image, points = current
                        if points and points[0] != cloud_stamp:
                            cloud_stamp = points[0]
                            await ws.send_str(points[1])
                        await ws.send_str(meta)
                        if image:
                            await ws.send_bytes(image)
        except ConnectionResetError:
            pass
        finally:
            clients.discard(ws)
            if not clients:
                on_disconnect()
                if activated:
                    idle = asyncio.get_running_loop().call_later(30, shutdown)
        return ws


    def shutdown():
        if not clients:
            raise web.GracefulExit()


    async def close_clients(_app):
        for ws in tuple(clients):
            await ws.close()


    async def index(_request):
        return web.FileResponse(Path(__file__).with_name('index.html'), headers={'Cache-Control':'no-store'})

    app = web.Application()
    app.router.add_get('/', index)
    app.router.add_get('/ws', connect)
    app.on_shutdown.append(close_clients)
    bind = dict(sock=socket.socket(fileno=3)) if activated else dict(host='127.0.0.1', port=8786)
    web.run_app(app, access_log=None, **bind)
