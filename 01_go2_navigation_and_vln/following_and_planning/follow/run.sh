#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
if [ "$#" -eq 0 ]; then set -- main.py; fi
case "$1" in
  main.py|footprint.py)
    exec 8>.runtime/vision.lock
    flock -n 8 || { echo "Go2 vision is already running" >&2; exit 1; }
    source ~/go2_platform/config/ros_env.sh ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$PWD/.runtime" YOLO_AUTOINSTALL=False MPLCONFIGDIR="$PWD/.runtime/mpl"
export XDG_CACHE_HOME="$PWD/.runtime/cache" PYTHONPATH="$PWD/.runtime/deps:$PYTHONPATH"
exec python3 -Bu "$@"
