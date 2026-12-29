#!/usr/bin/env bash
# 用 nohup 在后台启动场况模型全流程；断开 SSH 后继续运行。在 training/value 目录执行：
#   bash scripts/start_nohup.sh vg         # v2 第一步：全局场况模型 V_g（scripts/train_vg_server.sh）
#   bash scripts/start_nohup.sh sv         # v2 第二步：自身视角模型 V_h（scripts/train_sv_server.sh，需第一步通过）
# 可选环境变量：NPROC（卡数，默认全部 GPU）、PY、GRP_MODEL、HF_ENDPOINT（下载原始牌谱用的镜像）
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
if [ -f runs/train_server.pid ] && kill -0 "$(cat runs/train_server.pid)" 2>/dev/null; then
    echo "已有训练在运行（PID $(cat runs/train_server.pid)），先用 bash scripts/stop.sh 停止，或等待完成"
    exit 1
fi
if [ "${1:-}" = "vg" ]; then script=train_vg_server; metrics="runs/vg_*/metrics.jsonl"; done_hint="vg_results_*.tgz"
elif [ "${1:-}" = "sv" ]; then script=train_sv_server; metrics="runs/sv_*/metrics.jsonl"; done_hint="sv_results_*.tgz"
else echo "用法：bash scripts/start_nohup.sh vg|sv"; exit 1; fi
nohup setsid bash "scripts/$script.sh" >> "runs/$script.log" 2>&1 < /dev/null &
echo $! > runs/train_server.pid
echo "已在后台启动 $script，PID $(cat runs/train_server.pid)"
echo "看进度：  tail -f runs/$script.log        （Ctrl+C 只退出查看，不影响训练）"
echo "看指标：  tail -n 2 $metrics"
echo "看显卡：  watch -n 2 nvidia-smi"
echo "停止：    bash scripts/stop.sh                 （之后再 start_nohup.sh 会从 last.pt 续训，已完成的步骤会跳过）"
echo "完成标志：日志最后一行出现“全部完成”，并生成 $done_hint"
