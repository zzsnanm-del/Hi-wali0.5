#!/usr/bin/env bash
# Reproduction helper for the archived simulation task. Never starts hardware.
set -euo pipefail
: "${GO2_PROJECT:?Set the path of your prepared go2_demo extension project}"
cd "$GO2_PROJECT"
[[ -f source/go2_demo/go2_demo/assets/isaac_runtime/manifest.json ]] || {
  echo 'Missing local Isaac runtime assets' >&2
  exit 2
}
case "${1:-}" in
  train)
    exec python scripts/rsl_rl/train.py --task Go2-velocity-v0 --num_envs 400 --max_iterations 20 --seed 42 --headless ;;
  play)
    [[ -f "${2:-}" ]] || { echo 'Provide an absolute path to a trusted local checkpoint' >&2; exit 2; }
    exec python scripts/rsl_rl/play.py --task Go2-velocity-v0 --num_envs 1 --checkpoint "$2" ;;
  *) echo 'Usage: bash run_validation.sh train | play /path/to/model_19.pt' >&2; exit 2 ;;
esac
