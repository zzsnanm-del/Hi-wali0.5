#!/usr/bin/env bash
set -eo pipefail
source /workspace/deploy/miniforge3/etc/profile.d/conda.sh
conda activate dualmap
source /opt/ros/humble/setup.bash
export HOME=/task/home PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/task/cache/huggingface HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=/task/cache MPLCONFIGDIR=/task/cache/matplotlib MPLBACKEND=Agg
export ROS_LOG_DIR="$1/mapper_ros_logs" ROS_HOME=/task/home/.ros
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /workspace/DualMap
exec python -u /task/scripts/dualmap_node.py --run "$1"
