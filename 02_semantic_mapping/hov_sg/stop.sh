#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
[[ "$root" == "${HOVSG_ROOT:?Set the absolute workspace path}" ]] || exit 2
for name in hovsg-go2-sim-20261019 hovsg-go2-model-20261019; do
 if docker inspect "$name" >/dev/null 2>&1; then
  [[ "$(docker inspect -f '{{index .Config.Labels "codex.hovsg.workspace"}}' "$name")" == "$root" ]] || { echo "Ownership mismatch: $name"; exit 2; }
  docker stop "$name"
 fi
done
