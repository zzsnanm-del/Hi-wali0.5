#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
[[ "$root" == "${HOVSG_ROOT:?Set the absolute workspace path}" ]] || exit 2
name=hovsg-go2-sim-20261019
if docker inspect "$name" >/dev/null 2>&1; then
 [[ "$(docker inspect -f '{{index .Config.Labels "codex.hovsg.workspace"}}' "$name")" == "$root" ]] || exit 2
 [[ "$(docker inspect -f '{{.State.Running}}' "$name")" == true ]] || docker start "$name"
 exit 0
fi
for port in 18980 18981 18982; do
 if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then echo "Port occupied: $port"; exit 2; fi
done
docker run -d --name hovsg-go2-sim-20261019 --gpus all --cpus 6 --memory 12g --user "$(id -u):$(id -g)" --init --stop-timeout 30 \
 --label codex.hovsg.workspace="$root" \
 -p 127.0.0.1:18980:18980 -p 127.0.0.1:18981:18981 -p 127.0.0.1:18982:18982 \
 -v "$root:/task" -v "$HOME"/real2sim_mjlab:/workspace:ro  \
 -v /usr/local/cuda-12.4:/usr/local/cuda-12.4:ro \
 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
 --entrypoint /bin/bash "${HOVSG_IMAGE:?Set local Docker image}" /task/scripts/sim_entrypoint.sh
