#!/usr/bin/env bash
# 停止 start_nohup.sh 启动的场况模型训练（整个进程组，包括 torchrun 的各卡进程）。
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f runs/train_server.pid ] || { echo "没有 runs/train_server.pid"; exit 0; }
pid=$(cat runs/train_server.pid)
if kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"
    sleep 5
    kill -0 "$pid" 2>/dev/null && kill -KILL -- "-$pid" 2>/dev/null
    echo "已停止进程组 $pid"
else
    echo "进程 $pid 已不在运行"
fi
rm -f runs/train_server.pid
