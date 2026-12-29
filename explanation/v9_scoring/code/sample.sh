#!/bin/bash
# usage: sample.sh OUT_STACKS NSAMPLES ; runs prof_branch.py (repeats 10) on GPU0 and samples it with gdb
cd ~/DannyMaque/training/v9_work
PY=${PY:-python3}
env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 MALLOC_ARENA_MAX=4 PYTHONUNBUFFERED=1 RAYON_NUM_THREADS=8 \
  MJ_RESULT_DEVICE_LOCKS=1 MJ_INFERENCE_TRANSFER_DTYPE=bf16 MJ_GRAPH_FIXED_BATCH=64 MJ_GRAPH_MAX_BATCH=256 \
  MJ_OVERLAP_GRAPH_INPUT=1 MJ_POLICY_FP32_GUARD_MARGIN=0 MJ_HAND_ANALYSIS_CACHE=65536 MJ_GPU_SP_LIBRARY=auto \
  MJ_SHANTEN_CACHE_ENTRIES=0 nice -n 10 $PY prof_branch.py ../selfplay_v2_20261119 ../branch_opt_hT1LUL /tmp/v9b 10 4 > prof.log 2>&1 &
BENCH=$!
for i in $(seq 1 90); do sleep 2; grep -q seconds prof.log && break; done
rm -f "$1"
for i in $(seq 1 "$2"); do
  kill -0 $BENCH 2>/dev/null || break
  timeout 20 gdb -p $BENCH -batch -nx -ex "set print frame-arguments none" -ex "set print entry-values no" \
     -ex "thread apply all bt 40" >> "$1" 2>/dev/null
  sleep 0.3
done
wait $BENCH
grep seconds prof.log
