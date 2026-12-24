#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")"
source /opt/ros/jazzy/setup.bash
source "$HOME/agx_arm_ws/install/local_setup.bash"
exec /usr/bin/python3 nero_platform.py "$@"
