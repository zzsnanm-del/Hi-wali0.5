#!/usr/bin/env bash
set -e
cd "$HOME"/robot_ws/simrecon
source "$HOME"/miniconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
export OMP_NUM_THREADS=4
exec flock -n _deployment/706_video_mesh.lock python -u _deployment/extract_706_video_mesh.py
