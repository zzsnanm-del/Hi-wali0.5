#!/usr/bin/env bash
set -e
cd "$HOME"/robot_ws/simrecon
source "$HOME"/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
export OMP_NUM_THREADS=4
mkdir -p output/706_video_native_mesh_30000
# Wait for this experiment's training lock, then evaluate its completed model.
flock -x _deployment/706_geometry_training.lock python -u _deployment/extract_706_video_mesh.py \
  --iteration 30000 --run-name 706_2dgs_geometry_30k \
  > output/706_video_native_mesh_30000/extraction.log 2>&1
python -u _deployment/prepare_706_video_mesh_preview.py --iteration 30000 \
  > output/706_video_native_mesh_30000/preview_export.log 2>&1
