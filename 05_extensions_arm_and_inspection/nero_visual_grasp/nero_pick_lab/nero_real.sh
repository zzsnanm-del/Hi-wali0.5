#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
source /opt/ros/jazzy/setup.bash
source "$HOME"/agx_arm_ws/install/local_setup.bash
export PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 nero_real_platform.py "$@"
