#!/usr/bin/env bash
set -eo pipefail
run="$1"
export HOME=/task/home PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace/replicacad:/workspace/replica:/workspace/ros2_ws/src/osmo360_real2sim:/workspace/env/gsplat_pt28:/workspace/runtime_deps/lightglue
export CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH
export TORCH_CUDA_ARCH_LIST='8.9+PTX' TORCH_EXTENSIONS_DIR=/task/cache/torch_pt28
export TORCH_HOME=/workspace/runtime_deps/torch-cache XDG_CACHE_HOME=/task/cache
export MPLCONFIGDIR=/task/cache/matplotlib ROS_LOG_DIR="$run/ros_logs" ROS_HOME=/task/home/.ros
export HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$run"
pids=()
cleanup() {
  for p in "${pids[@]}"; do kill -INT "$p" 2>/dev/null || true; done
  for _ in $(seq 1 50); do
    alive=0; for p in "${pids[@]}"; do ! kill -0 "$p" 2>/dev/null || alive=1; done
    [[ "$alive" == 1 ]] || break
    sleep .1
  done
  for p in "${pids[@]}"; do kill -KILL "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ready() {
  local file="$1" word="$2" pid="$3"
  for _ in $(seq 1 360); do
    kill -0 "$pid" 2>/dev/null || { tail -n 30 "$file"; return 1; }
    grep -q "$word" "$file" && return 0
    sleep .5
  done
  return 1
}
profile=/task/config/scene-profile.json
scene_id="${DUALMAP_SCENE_ID:-replicacad_go2_apt1_v1}"
policy=/workspace/logs/go2_official_stage1_20261017/deployment/policy.ts
/opt/venv/bin/python /workspace/replicacad/check_go2_deployment.py --policy "$policy" \
  --report /workspace/logs/go2_official_stage1_20261017/evaluation/report.json >"$run/policy_gate.json"
/opt/venv/bin/python -u /workspace/replicacad/fast_physics_server.py \
  --robot go2 --policy "$policy" --scene "${DUALMAP_PHYSICS_SCENE:-/workspace/habitat_gs_data/replicacad/physics/apt1_go2_v1}" \
  --port 15711 --web-port 18881 --view-rate 10 --rate 20 --dualmap-run "$run" >"$run/physics.log" 2>&1 &
pids+=("$!")
ready "$run/physics.log" 'ReplicaCAD fast physics ready' "${pids[-1]}"
if [[ "$scene_id" == room706_v1 ]]; then
  /opt/venv/bin/python -u /task/scripts/room706_camera_server.py --scene /task/scenes/706 --run "$run" \
    --port 15712 --physics-port 15711 >"$run/camera.log" 2>&1 &
  pids+=("$!")
  ready "$run/camera.log" 'ROOM706_CAMERA_READY' "${pids[-1]}"
else
/workspace/env/habitat033/bin/python -u /workspace/replicacad/cad_physics_server.py \
  --assets /workspace/habitat_gs_data/replicacad/interactive_v1_6 --port 15712 --physics-port 15711 \
  --record-dir "$run" >"$run/camera.log" 2>&1 &
pids+=("$!")
ready "$run/camera.log" 'ReplicaCAD camera ready' "${pids[-1]}"
fi
source /opt/ros/humble/setup.bash
/opt/venv/bin/python -u /task/scripts/sim_sensor_bridge.py --run "$run" >"$run/sensors.log" 2>&1 &
pids+=("$!")
ready "$run/sensors.log" 'DUALMAP_SIM_SENSORS_READY' "${pids[-1]}"
/opt/venv/bin/python -u /task/scripts/input_adapter.py >"$run/adapter.log" 2>&1 &
pids+=("$!")
/opt/venv/bin/python -u /task/scripts/control_node.py --run "$run" >"$run/control.log" 2>&1 &
pids+=("$!")
echo 'DUALMAP_SIM_READY domain=81 console=18882 map=18880 physics=18881 pose_source=simulation'
wait -n "${pids[@]}"
