#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
source ../env.sh
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
out="$1"
exec >"$out/server.log" 2>&1
exec nice -n 15 ionice -c 3 python -u scripts/cpu_server.py "$2" "$out/READY"
