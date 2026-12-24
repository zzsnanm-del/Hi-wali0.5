#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
[[ "$root" == "${DUALMAP_ROOT:?Set the absolute workspace path}" ]] || { echo 'Unexpected workspace'; exit 2; }
scene_id=replicacad_go2_apt1_v1
physics_scene=/workspace/habitat_gs_data/replicacad/physics/apt1_go2_v1
if [[ -f "$root/config/scene-profile.json" ]]; then
  scene_id="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["scene_id"])' "$root/config/scene-profile.json")"
  if [[ "$scene_id" == room706_v1 ]]; then physics_scene=/task/scenes/706; fi
fi
preload="${1:-}"
if [[ -n "$preload" ]]; then
  preload="$(realpath "$preload")"
  [[ "$preload" == "$root"/runs/*/map && -f "$preload/layout.pcd" ]] || { echo 'Expected an own saved map directory'; exit 2; }
  preload="/task/${preload#"$root"/}"
fi
for name in dualmap-go2-sim-20261017 dualmap-go2-mapper-20261017; do
  if docker container inspect "$name" >/dev/null 2>&1; then echo "Own container exists: $name. Use stop.sh first."; exit 2; fi
done
mkdir -p "$root/src/DualMap/model"
for port in 15711 15712 18880 18881 18882; do
  if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then echo "Port occupied: $port"; exit 2; fi
done
run="$root/runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run"
printf '%s\n' "$run" >"$root/state/current-run"
printf '%s\n' 'calculate_path: false' 'get_goal_mode: inquiry' 'inquiry_sentence: chair' 'trigger_find_next: false' >"$run/actions.yaml"
trap 'bash "$root/stop.sh"' ERR
common=(--gpus all --network host --ipc host --user "$(id -u):$(id -g)" --init --stop-timeout 20
  --label codex.dualmap.workspace="$root"
  -v "$root:/task" -e ROS_DOMAIN_ID=81 -e ROS_LOCALHOST_ONLY=1
  -e DUALMAP_POSE_SOURCE=simulation -e DUALMAP_THREE_VIEW=1
  -e DUALMAP_SCENE_ID="$scene_id" -e DUALMAP_PHYSICS_SCENE="$physics_scene"
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/task/config/udp-only.xml
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display)
docker run -d --name dualmap-go2-sim-20261017 "${common[@]}" --cpus 6 --memory 16g \
  -v "$HOME"/real2sim_mjlab:/workspace:ro \
   \
  -v "$root/src/mjlab/replicacad:/workspace/replicacad:ro" \
  -v "$root/src/mjlab/replica:/workspace/replica:ro" \
  -v "$root/src/mjlab/ros2_ws/src/osmo360_real2sim:/workspace/ros2_ws/src/osmo360_real2sim:ro" \
  -v /usr/local/cuda-12.4:/usr/local/cuda-12.4:ro \
  --entrypoint /bin/bash "$(cat "$root/config/sim-image.txt")" /task/scripts/sim_entrypoint.sh "/task/runs/$(basename "$run")"
docker run -d --name dualmap-go2-mapper-20261017 "${common[@]}" --cpus 6 --memory 18g \
  -e DUALMAP_PRELOAD_DIR="$preload" \
  -v "$HOME"/software/dualmap-deploy:/workspace/deploy:ro \
  -v "$root/src/DualMap:/workspace/DualMap:ro" \
  -v "$HOME"/software/DualMap/model:/workspace/DualMap/model:ro \
  --entrypoint /bin/bash "$(cat "$root/config/mapper-image.txt")" /task/scripts/mapper_entrypoint.sh "/task/runs/$(basename "$run")"
echo "Run: $run"
echo 'Three-view console on server loopback: http://127.0.0.1:18882'
