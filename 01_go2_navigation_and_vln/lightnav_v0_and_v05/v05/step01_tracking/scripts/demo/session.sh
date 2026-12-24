#!/bin/bash
# 仅在本机网页持有 SSH 会话时运行。退出只清理自己启动的服务。
set -eu
umask 077
cd "$HOME"/robot_ws/lightnav-0.5
source env.sh
demo="$D/step01_tracking/scripts/demo"
task=${1:-tracking}
case "$task" in tracking|vlnce) ;; *) exit 2 ;; esac
unit=ln05-demo-$$
exec 9>"$demo/session.lock"
flock -n 9 || { echo '已有预览会话，稍后重试'; exit 1; }
test -z "$(ss -H -lnt 'sport = :8050')" || { echo '推理端口 8050 已占用'; exit 1; }
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
test "$free" -ge 26000 || { echo "GPU 可用显存仅 $free MiB，请等待训练结束"; exit 1; }
rm -f "$demo/READY"
systemd-run --user --quiet --collect --unit="$unit" -p TimeoutStopSec=20s --working-directory="$D/repo" /bin/bash "$demo/start.sh" "$demo" vllm_local "$task"
trap 'systemctl --user stop "$unit" || true; rm -f "$demo/READY"' EXIT
for i in {1..100}; do
  systemctl --user is-active --quiet "$unit" || break
  if test -f "$demo/READY"; then
    echo READY
    read -r _ || true
    exit 0
  fi
  sleep 1
done
echo '模型启动失败，请检查服务器 demo/vllm_local.log'
