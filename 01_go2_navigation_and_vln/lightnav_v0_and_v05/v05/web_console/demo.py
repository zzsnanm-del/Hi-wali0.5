"""GPU 服务器端 Web 控制台后端：直接本地启动 vLLM 推理服务，经有线内网直连 Jetson 运动控制。"""
import asyncio as aio
import json
import os
import struct
from pathlib import Path
from aiohttp import web

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BIND_HOST = os.environ.get("WEB_HOST", "127.0.0.1")
BIND_PORT = int(os.environ.get("WEB_PORT", "8765"))
ALLOWED_HOSTS = {f"{BIND_HOST}:{BIND_PORT}", f"127.0.0.1:{BIND_PORT}", f"localhost:{BIND_PORT}"}

SSH = ("ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
       "-oConnectTimeout=6", "-oServerAliveInterval=10", "-oServerAliveCountMax=3")
EDGE = os.environ["LIGHTNAV_EDGE"]
GPU_SCRIPT = str(BASE / "step01_tracking/scripts/demo/session.sh")
JETSON = """cd ~/robot_ws/lightnav-0.5 && source ~/go2_platform/config/ros_env.sh >/dev/null &&
    exec env ROS_DOMAIN_ID=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python3 -Bu main.py --web""".replace("\n", " ")

active = aio.Lock()
gpu = None
ready = False
idle = None


async def ssh_edge(command):
    return await aio.create_subprocess_exec(
        *SSH, EDGE, command,
        stdin=aio.subprocess.PIPE,
        stdout=aio.subprocess.PIPE,
        stderr=aio.subprocess.STDOUT,
        limit=1024 * 1024,
    )


async def run_local_gpu():
    return await aio.create_subprocess_exec(
        "bash", GPU_SCRIPT, "tracking",
        stdin=aio.subprocess.PIPE,
        stdout=aio.subprocess.PIPE,
        stderr=aio.subprocess.STDOUT,
        limit=1024 * 1024,
    )


async def close(proc):
    if proc.stdin and not proc.stdin.is_closing():
        proc.stdin.close()

    async def drain():
        while await proc.stdout.read(65536):
            pass
        await proc.wait()

    try:
        await aio.wait_for(drain(), 12)
    except aio.TimeoutError:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()


async def release():
    global gpu, ready
    if gpu:
        ready = False
        proc, gpu = gpu, None
        await close(proc)


async def run_session(ws, instruction, link):
    global gpu, ready
    if not gpu or gpu.returncode is not None:
        await ws.send_json(dict(kind="state", state="CONNECTING", text="正在加载 LightNav-0.5 Follow 模型（首次约 30 秒）"))
        ready = False
        gpu = await run_local_gpu()
        line = await aio.wait_for(gpu.stdout.readline(), 120)
        if line.strip() != b"READY":
            await release()
            raise RuntimeError(line.decode(errors="replace").strip() or "推理服务启动失败")
        ready = True
    await ws.send_json(dict(kind="state", state="RUNNING", text="模型就绪，正在启动 Go2 跟随"))
    proc = await ssh_edge(JETSON)
    try:
        proc.stdin.write((json.dumps(instruction) + "\n").encode())
        await proc.stdin.drain()
        link.append(proc.stdin)
        last = ""
        async for line in proc.stdout:
            msg = line.decode(errors="replace").strip()
            if msg.startswith("{\"kind\":"):
                await ws.send_str(msg)
            elif msg:
                last = msg
        if await proc.wait():
            raise RuntimeError(last or "Jetson 连接已中断")
    finally:
        link.clear()
        await close(proc)


def check_origin(request):
    origin = request.headers.get("Origin")
    if request.host not in ALLOWED_HOSTS:
        raise web.HTTPForbidden()
    if origin and origin != "http://" + request.host:
        raise web.HTTPForbidden()


viewers = set()
reader = None


async def camera():
    global reader
    proc = None
    try:
        proc = await ssh_edge("cd ~/robot_ws/lightnav-0.5 && exec python3 -Bu camera.py --rgb")
        while viewers:
            header = await aio.wait_for(proc.stdout.readexactly(8), 8)
            size = struct.unpack_from("!I", header)[0]
            if not 0 < size <= 256 * 1024:
                raise RuntimeError("RGB 数据流异常")
            frame = header[4:] + await aio.wait_for(proc.stdout.readexactly(size), 4)
            for queue in viewers:
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait(frame)
    except (OSError, RuntimeError, aio.IncompleteReadError, aio.TimeoutError) as e:
        print("RGB unavailable:", type(e).__name__)
    finally:
        if proc:
            await close(proc)
        reader = None
        for queue in viewers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(None)


async def rgb(request):
    global reader
    check_origin(request)
    ws = web.WebSocketResponse(heartbeat=12)
    await ws.prepare(request)
    queue = aio.Queue(1)
    viewers.add(queue)
    if not reader:
        reader = aio.create_task(camera())
    try:
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                break
            frame = await queue.get()
            if not frame:
                break
            await ws.send_bytes(frame)
    except ConnectionResetError:
        pass
    finally:
        viewers.discard(queue)
        await ws.close()
    return ws


async def stream(request):
    global idle
    check_origin(request)
    ws = web.WebSocketResponse(heartbeat=15, max_msg_size=16384)
    await ws.prepare(request)
    instruction = (await ws.receive_str(timeout=20)).strip()
    if not instruction or active.locked():
        await ws.send_json(dict(kind="error", text="请输入指令" if not instruction else "上次任务尚未结束，请稍后重试"))
        await ws.close()
        return ws

    async with active:
        if idle:
            idle.cancel()
        link = []

        async def wait_stop():
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT and msg.data == "stop":
                    break
            if link and not link[0].is_closing():
                try:
                    link[0].write(b"stop\n")
                    await link[0].drain()
                except OSError:
                    pass
                link[0].close()

        task = aio.create_task(run_session(ws, instruction, link))
        stop = aio.create_task(wait_stop())
        try:
            done, _ = await aio.wait([task, stop], return_when=aio.FIRST_COMPLETED)
            if task in done:
                await task
            elif link:
                await aio.wait_for(task, 5)
        except Exception as exc:
            if not ws.closed:
                await ws.send_json(dict(kind="error", text=str(exc) or "服务连接超时"))
        finally:
            task.cancel()
            stop.cancel()
            await aio.gather(task, stop, return_exceptions=True)
            if gpu and not ready:
                await release()
            idle = aio.get_running_loop().call_later(180, lambda: aio.create_task(release()))
            await ws.close()
    return ws


async def index(request):
    return web.FileResponse(
        HERE / "index.html",
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": (
                "default-src 'self'; img-src blob: data:; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self' ws://127.0.0.1:8765 ws://localhost:8765; frame-ancestors 'none'"
            ),
        },
    )


async def cleanup(app):
    if reader:
        reader.cancel()
        await aio.gather(reader, return_exceptions=True)
    await release()


app = web.Application()
app.router.add_get("/", index)
app.router.add_get("/stream", stream)
app.router.add_get("/rgb", rgb)
app.on_cleanup.append(cleanup)
web.run_app(app, host=BIND_HOST, port=BIND_PORT, access_log=None)
