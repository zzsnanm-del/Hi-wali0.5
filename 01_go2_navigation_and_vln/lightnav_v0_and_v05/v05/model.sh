set -eu
cd "$HOME"/robot_ws/lightnav-0.5
source env.sh
exec python -u download.py >>logs/model.log 2>&1
