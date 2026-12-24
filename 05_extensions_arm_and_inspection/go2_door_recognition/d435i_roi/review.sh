#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec ../deepdoors2_dinov3_binary/run-python.sh -u "$PWD/review.py" "$@"
