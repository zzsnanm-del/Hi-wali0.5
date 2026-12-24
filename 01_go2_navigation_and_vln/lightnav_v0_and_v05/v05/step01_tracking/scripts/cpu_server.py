"""CPU-only LightNav-0.5 diagnostic. Does not edit the checkout or touch robot APIs."""
import os, sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from lightnav.serving import ws_server
from lightnav.inference import engine

if torch.cuda.is_available():
    raise RuntimeError("GPU must be hidden for this diagnostic")
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

# Only the engine module sees this proxy. Skip the two GPU timer barriers in
# _generate_hf. Forward all other torch / torch.cuda calls unchanged.
class CpuTimer:
    def synchronize(self, device=None):
        if device is not None:
            raise ValueError("Unexpected explicit CUDA device")
    def __getattr__(self, key):
        return getattr(torch.cuda, key)

class CpuTorch:
    cuda = CpuTimer()
    def __getattr__(self, key):
        return getattr(torch,key)

engine.torch=CpuTorch()
# Optional direct Jetson test. Keep the default test restricted to loopback.
host = '127.0.0.1'
if os.getenv('LN05_JETSON_TEST') == '1':
    host = os.getenv('LIGHTNAV_BIND', '127.0.0.1')
    original_handler = ws_server.make_handler

    def jetson_handler(service):
        handler = original_handler(service)

        async def accept(ws):
            if ws.remote_address[0] != os.getenv('LIGHTNAV_CLIENT', '127.0.0.1'):
                await ws.close(1008, 'Jetson only')
                return
            await handler(ws)
        return accept

    ws_server.make_handler = jetson_handler

root=Path(__file__).resolve().parents[2]
print('CPU test: official HF, no CUDA timing barriers, torch', torch.__version__)
print('Server module:',ws_server.__file__)
raise SystemExit(ws_server.main([
    '--task','tracking','--backend','hf','--device','cpu',
    '--model_path',str(root/'checkpoints/LightNav-0.5'),
    '--max_batch_size','1','--host',host,'--port',sys.argv[1],
    '--ready_file',sys.argv[2],'--no_warmup'
]))
