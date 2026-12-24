import os, sys
from pathlib import Path

if __name__ == "__main__":
    from lightnav.serving import ws_server
    make_handler = ws_server.make_handler

    def restricted(service):
        handle = make_handler(service)
        async def accept(ws):
            if ws.remote_address[0] not in os.getenv("LIGHTNAV_CLIENT", "127.0.0.1").split(","):
                await ws.close(1008, "Jetson only")
                return
            await handle(ws)
        return accept

    ws_server.make_handler = restricted
    sys.exit(ws_server.main([
        "--model_path", os.environ["D"] + "/checkpoints/LightNav-0.5",
        "--task", sys.argv[2],
        "--host", os.getenv("LIGHTNAV_BIND", "127.0.0.1"),
        "--port", "8050",
        "--max_batch_size", "1",
        "--gpu_memory_utilization", "0.52",
        "--quantization", "fp8_llm_only",
        "--ready_file", str(Path(__file__).with_name("READY")),
        "--backend", sys.argv[1],
    ]))
