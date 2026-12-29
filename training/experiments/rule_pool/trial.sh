#!/bin/bash
# 试跑：bash trial.sh PY GPU LINE...  依次每条线按正式配置跑两轮，写进 runs/trial/。每轮存快照，用来检查换权重。
cd "$(dirname "$0")"; PY=$1; GPU=$2; shift 2
for l in "$@"; do bash run.sh "$PY" "$GPU" "$l" "runs/trial/$l" --max-iters 2 --set schedule.snapshot_every=1; done
