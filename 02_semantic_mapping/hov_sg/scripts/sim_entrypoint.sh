#!/usr/bin/env bash
set -eo pipefail
export HOME=/task/home/sim PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/task/scripts:/workspace/replicacad:/workspace/replica:/workspace/ros2_ws/src/osmo360_real2sim
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet CUDA_HOME=/usr/local/cuda-12.4
export XDG_CACHE_HOME=/task/cache/sim TORCH_HOME=/task/cache/torch
mkdir -p "$HOME" /task/runs/live
pids=()
cleanup(){ for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 143' TERM
ready(){ for _ in $(seq 1 240); do kill -0 "$3" 2>/dev/null || { tail -30 "$1"; return 1; }; if grep -q "$2" "$1"; then return 0; fi; sleep .5; done; return 1; }
scene="$(/opt/venv/bin/python /task/scripts/robot_config.py scene)"
policy="$(/opt/venv/bin/python /task/scripts/robot_config.py policy)"
: > /task/logs/physics.log
/opt/venv/bin/python -u /task/scripts/physics_server.py --robot go2 --device cpu --policy "$policy" --scene "$scene" --port 15811 --web-port 0 --rate 20 > /task/logs/physics.log 2>&1 &
pids+=("$!")
ready /task/logs/physics.log 'fast physics ready' "${pids[-1]}"
: > /task/logs/camera.log
/workspace/env/habitat033/bin/python -u /task/scripts/camera_server.py --assets "$(/opt/venv/bin/python /task/scripts/scene_config.py assets)" --scene "$(/opt/venv/bin/python /task/scripts/scene_config.py camera_scene)" --dataset-config "$(/opt/venv/bin/python /task/scripts/scene_config.py dataset_config)" --port 15812 --physics-port 15811 --record-dir /task/runs/live > /task/logs/camera.log 2>&1 &
pids+=("$!")
ready /task/logs/camera.log 'camera ready' "${pids[-1]}"
/opt/venv/bin/python -u /task/scripts/workbench.py > /task/logs/workbench.log 2>&1 &
pids+=("$!")
wait -n "${pids[@]}"
