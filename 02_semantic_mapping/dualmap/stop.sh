#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
for name in dualmap-go2-mapper-20261017 dualmap-go2-sim-20261017; do
  if docker container inspect "$name" >/dev/null 2>&1; then
    label="$(docker inspect "$name" --format '{{index .Config.Labels "codex.dualmap.workspace"}}')"
    [[ "$label" == "$root" ]] || { echo "Ownership mismatch: $name"; exit 2; }
    if [[ "$(docker inspect "$name" --format '{{.State.Running}}')" == true ]]; then
      docker stop --time 20 "$name" >/dev/null
    fi
    if [[ -f "$root/state/current-run" ]]; then
      run="$(cat "$root/state/current-run")"
      docker logs "$name" >"$run/$name-container.log" 2>&1
    fi
    docker rm "$name" >/dev/null
  fi
done
