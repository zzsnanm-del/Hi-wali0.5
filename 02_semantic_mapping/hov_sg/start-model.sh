#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
[[ "$root" == "${HOVSG_ROOT:?Set the absolute workspace path}" ]] || exit 2
name=hovsg-go2-model-20261019
if docker inspect "$name" >/dev/null 2>&1; then
 [[ "$(docker inspect -f '{{index .Config.Labels "codex.hovsg.workspace"}}' "$name")" == "$root" ]] || exit 2
 [[ "$(docker inspect -f '{{.State.Running}}' "$name")" == true ]] || docker start "$name"
 exit 0
fi
docker run -d --name "$name" --gpus all --cpus 4 --memory 24g --user "$(id -u):$(id -g)" --workdir /task/src/HOV-SG --init --stop-timeout 30 \
 --label codex.hovsg.workspace="$root" \
 -v "$root:/task" -v "$HOME"/real2sim_mjlab/habitat_gs_data/hssd:/assets/hssd:ro \
 -e HOME=/task/home -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/task/src/HOV-SG:/task/scripts \
 -e HOVSG_MPL_BACKEND=Agg -e MPLBACKEND=Agg -e HF_HUB_OFFLINE=1 -e HF_HOME=/task/cache/huggingface \
 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=4 \
 --entrypoint /bin/bash "${HOVSG_IMAGE:?Set local Docker image}" \
 -c 'exec /task/envs/hovsg/bin/python -u /task/scripts/model_service.py >> /task/logs/model-service.log 2>&1'
