#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
ROOT="$(pwd -P)"
SHARED_PYTHON="${DOOR_PYTHON:-$(command -v python3)}"
if [[ ! -x "$SHARED_PYTHON" ]]; then
    printf '找不到共享的 GPU Python：%s\n' "$SHARED_PYTHON" >&2
    exit 1
fi
mkdir -p "$ROOT/.tmp" "$ROOT/.cache" "$ROOT/.deps"
export TMPDIR="$ROOT/.tmp"
export XDG_CACHE_HOME="$ROOT/.cache"
export TORCH_HOME="$ROOT/.cache/torch"
export HF_HOME="$ROOT/.cache/huggingface"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export CUDA_CACHE_PATH="$ROOT/.cache/cuda"
export TRITON_CACHE_DIR="$ROOT/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/.cache/torchinductor"
export PYTHONPATH="$ROOT/.deps"
exec "$SHARED_PYTHON" -s -B "$@"
