#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
PACKAGE_ROOT="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-open}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in
  verify)
    exec "${PYTHON_BIN:-python3}" "$PACKAGE_ROOT/scripts/verify_package.py" --package-root "$PACKAGE_ROOT" "$@"
    ;;
  open|validate|validate-doors) ;;
  *) echo 'Usage: ./launch.sh {open|validate|validate-doors|verify} [options]' >&2; exit 2 ;;
esac
if [[ -n "${ISAAC_SIM_PYTHON:-}" ]]; then
  RUNTIME="$ISAAC_SIM_PYTHON"
elif [[ -n "${ISAAC_SIM_PATH:-}" ]]; then
  RUNTIME="$ISAAC_SIM_PATH/python.sh"
else
  echo 'Set ISAAC_SIM_PATH to your Isaac Sim binary installation, or ISAAC_SIM_PYTHON to its Python launcher.' >&2
  echo 'Example: ISAAC_SIM_PATH=/path/to/isaacsim ./launch.sh open' >&2
  exit 2
fi
if [[ ! -x "$RUNTIME" ]]; then echo "Isaac Sim Python launcher is not executable: $RUNTIME" >&2; exit 2; fi
SCRIPT="open_scene.py"
if [[ "$MODE" == validate ]]; then SCRIPT="validate_scene.py"; fi
if [[ "$MODE" == validate-doors ]]; then SCRIPT="validate_doors.py"; fi
exec "$RUNTIME" "$PACKAGE_ROOT/scripts/$SCRIPT" --package-root "$PACKAGE_ROOT" "$@"
