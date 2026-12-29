#!/bin/bash
# bash run.sh 输出目录 目标轮数 [其他参数]。用满 3090 两张卡，重跑同一条命令即续训。停：touch runs/STOP。
cd "$(dirname "$0")"; PY=${PY:-python3}; OUT=$1; T=$2; shift 2; mkdir -p "$OUT"
for try in 1 2 3 4 5 6; do
  env CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=6 MALLOC_ARENA_MAX=4 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore \
    MJ_GRAPH_FIXED_BATCH=64 MJ_GRAPH_MAX_BATCH=256 MJ_INFERENCE_TRANSFER_DTYPE=bf16 MJ_HAND_ANALYSIS_CACHE=65536 MJ_GPU_SP_LIBRARY=auto MJ_RESULT_DEVICE_LOCKS=1 \
    MJ_OVERLAP_GRAPH_INPUT=1 MJ_SHANTEN_CACHE_ENTRIES=0 MJ_POLICY_FP32_GUARD_MARGIN=0 nice -n 10 "$PY" train.py --out "$OUT" --target "$T" "$@" >> "$OUT/train.log" 2>&1
  code=$?; echo "$(date '+%F %T') exit $code" >> "$OUT/exit.log"; [ $code = 0 ] || [ $code = 76 ] && exit $code
  [ "$ONCE" = 1 ] && exit $code; sleep 30
done
exit 1
