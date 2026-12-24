#!/usr/bin/env bash
set -e
cd "$HOME"/robot_ws/simrecon
source "$HOME"/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
export OMP_NUM_THREADS=4
# This checkpoint was produced by this experiment, not downloaded externally.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec flock -n _deployment/706_geometry_training.lock python -u train_2dgs.py \
  -s "$HOME"/robot_ws/simrecon/data/706_2dgs_pilot \
  -m "$HOME"/robot_ws/simrecon/output/706_2dgs_geometry_30k \
  -r 2 --data_device cpu --iterations 30000 \
  --start_checkpoint "$HOME"/robot_ws/simrecon/output/706_2dgs_preview/chkpnt7000.pth \
  --save_iterations 15000 30000 --test_iterations 15000 30000 \
  --checkpoint_iterations 30000 --port 16069
