#!/bin/bash
# 两张卡各 4 个进程，已完成的自动跳过。结束写 HIDDEN_DONE，出错写 HIDDEN_FAILED。
cd "$(dirname "$0")"; mkdir -p hidden logs; rm -f HIDDEN_DONE HIDDEN_FAILED; export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python3}; pids=()
for i in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$((i % 2)) $PY hidden_run.py $i 8 "$@" >> logs/h$i.log 2>&1 & pids+=($!); done
bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done; [ $bad = 0 ] && touch HIDDEN_DONE || touch HIDDEN_FAILED
