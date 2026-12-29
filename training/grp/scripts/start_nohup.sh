#!/usr/bin/env bash
# 用 nohup 在后台启动 GRP 全流程训练；断开 SSH 后继续运行。在 training/grp 目录执行：
#   bash scripts/start_nohup.sh
# 可选环境变量：NPROC（主线卡数，默认 1）、PY（python 解释器，默认 python3）、DATA（数据路径）
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
if [ -f runs/train_server.pid ] && kill -0 "$(cat runs/train_server.pid)" 2>/dev/null; then
    echo "已有训练在运行（PID $(cat runs/train_server.pid)），先用 bash scripts/stop.sh 停止，或等待完成"
    exit 1
fi
# setsid 让整个流程成为独立进程组，stop.sh 能一次停掉 torchrun 及其所有子进程
nohup setsid bash scripts/train_server.sh >> runs/train_server.log 2>&1 < /dev/null &
echo $! > runs/train_server.pid
echo "已在后台启动，PID $(cat runs/train_server.pid)"
echo "看进度：  tail -f runs/train_server.log        （Ctrl+C 只退出查看，不影响训练）"
echo "看显卡：  watch -n 2 nvidia-smi"
echo "看指标：  tail -n 3 runs/grp_transformer/metrics.jsonl"
echo "停止：    bash scripts/stop.sh                 （之后再 start_nohup.sh 会从 last.pt 续训）"
echo "完成标志：日志最后一行出现“全部完成”，并生成 grp_results_*.tgz"
