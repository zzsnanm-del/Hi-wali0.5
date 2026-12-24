#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/robot_ws/simrecon"
[[ -f data/706_2dgs_pilot/preparation_report.json && ! -e output/706_2dgs_preview ]] || {
  echo 'Check the prepared dataset and use a fresh output directory.' >&2
  exit 2
}
exec python -u train_2dgs.py -s "$PWD/data/706_2dgs_pilot" -m "$PWD/output/706_2dgs_preview" --iterations 7000 --save_iterations 7000 --test_iterations 7000 --checkpoint_iterations 7000 -r 2 --data_device cpu --port 0
