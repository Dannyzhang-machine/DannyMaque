#!/bin/bash
# usage: smoke.sh PY TREE CONFIG GPU OUT  -- one reduced iteration with the supervisor's environment
PY=$1; TREE=$2; CFG=$3; GPU=$4; OUT=$5
rm -rf "$OUT"
cd "$TREE"
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=6 MALLOC_ARENA_MAX=4 \
 PYTHONUNBUFFERED=1 MJ_TOURNAMENT_BLOCKS=4 MJ_GRAPH_FIXED_BATCH=64 MJ_GRAPH_MAX_BATCH=256 MJ_INFERENCE_TRANSFER_DTYPE=bf16 \
 MJ_HAND_ANALYSIS_CACHE=65536 MJ_GPU_SP_LIBRARY=auto MJ_RESULT_DEVICE_LOCKS=1 MJ_OVERLAP_GRAPH_INPUT=1 \
 MJ_SHANTEN_CACHE_ENTRIES=0 MJ_POLICY_FP32_GUARD_MARGIN=0 \
 nice -n 19 $PY -m mjselfplay.train_rl --config "$CFG" --out-dir "$OUT" --max-iters 1 --no-trace \
   --set branch.max_positions=512 rollout.seeds_per_iter=32 > "$OUT.log" 2>&1
echo "exit $? $OUT"
