#!/bin/bash
# 四个进程分两张卡。结束写 BOX_DONE，出错写 BOX_FAILED
cd "$(dirname "$0")"; rm -f BOX_DONE BOX_FAILED; export EX=$PWD/ex OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
while pgrep -f 'prepare_boxes.py 0 15' > /dev/null; do sleep 2; done; pids=()
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$((i % 2)) python3 prepare_boxes.py $i 4 "$@" > logs/b$i.log 2>&1 & pids+=($!); done
bad=0; for p in "${pids[@]}"; do wait $p || bad=1; done; [ $bad = 0 ] && touch BOX_DONE || touch BOX_FAILED
