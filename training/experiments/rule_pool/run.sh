#!/bin/bash
# 跑一条线：bash run.sh PY GPU LINE OUT [train_rl 的其他参数]。同一条命令重跑即续训。
# 退出码 77 = 到了同步点，先把其他线的快照放进 runs/pool/rXXX/。
set -uo pipefail
cd "$(dirname "$0")"
PY=$1; GPU=$2; LINE=$3; OUT=$4; shift 4
mkdir -p "$OUT"
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=6 \
  MALLOC_ARENA_MAX=4 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 MJ_GRAPH_FIXED_BATCH=64 MJ_GRAPH_MAX_BATCH=256 \
  MJ_INFERENCE_TRANSFER_DTYPE=bf16 MJ_HAND_ANALYSIS_CACHE=65536 MJ_GPU_SP_LIBRARY=auto MJ_RESULT_DEVICE_LOCKS=1 \
  MJ_OVERLAP_GRAPH_INPUT=1 MJ_SHANTEN_CACHE_ENTRIES=0 MJ_POLICY_FP32_GUARD_MARGIN=0 \
  nice -n 19 "$PY" -m mjselfplay.train_rl --config "configs/$LINE.json" --out-dir "$OUT" --resume "$@" >> "$OUT/train.log" 2>&1
code=$?
echo "$(date '+%F %T') $LINE exit $code" | tee -a "$OUT/exit.log"
exit $code
