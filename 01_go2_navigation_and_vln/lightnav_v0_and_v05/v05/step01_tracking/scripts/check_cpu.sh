#!/usr/bin/env bash
# 服务器端单次回环测试。完成、报错或收到终止信号时释放本次服务。
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source ../env.sh
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
run=$(bash scripts/begin.sh)
echo "$run"
unit=$(cat "$run/unit")
trap 'systemctl --user stop "$unit" >/dev/null 2>&1 || true' EXIT
trap 'exit 130' INT TERM
for _ in {1..150};do
  if [[ -f "$run/READY" ]]; then break;fi
  systemctl --user is-active --quiet "$unit" || { tail "$run/server.log"; exit 1; }
  sleep 1
done
test -f "$run/READY" || { echo "Server not ready"; exit 1; }
python -u scripts/probe.py "$run" 2>&1 |tee "$run/client.log"
python scripts/replay_rvq.py "$run" |tee "$run/replay.txt"
