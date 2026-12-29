#!/bin/bash
# 两张卡各 3 个进程，已完成的规则自动跳过。全部结束写 DONE，有进程出错写 FAILED。
cd "$(dirname "$0")"; mkdir -p results logs; rm -f DONE FAILED; export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python3}; pids=()
for i in 0 1 2 3 4 5; do CUDA_VISIBLE_DEVICES=$((i % 2)) $PY run.py $i 6 "$@" >> logs/w$i.log 2>&1 & pids+=($!); done
bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done; [ $bad = 0 ] && touch DONE || touch FAILED
