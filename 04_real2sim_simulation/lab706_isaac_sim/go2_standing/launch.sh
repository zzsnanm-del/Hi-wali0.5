#!/usr/bin/env bash
set -euo pipefail
ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
if [[ -z "${ISAACLAB_PATH:-}" || -z "${ISAAC_SIM_PATH:-}" || -z "${ISAACLAB_PYTHON:-}" ]]; then
  echo 'Set ISAACLAB_PATH, ISAAC_SIM_PATH and ISAACLAB_PYTHON (the prepared Isaac Lab Python executable).' >&2
  exit 2
fi
# NVIDIA setup scripts can refer to unset variables; isolate nounset while sourcing.
set +u
source "$ISAAC_SIM_PATH/setup_conda_env.sh"
set -u
export PYTHONPATH="$ISAACLAB_PATH/source/isaaclab:$ISAACLAB_PATH/source/isaaclab_assets:${PYTHONPATH:-}"
exec "$ISAACLAB_PYTHON" "$ROOT/scripts/view_room_go2.py" "$@"
