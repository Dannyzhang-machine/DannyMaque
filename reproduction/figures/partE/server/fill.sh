#!/bin/bash
# 用空着的第二张卡补剩下的点，两个进程；另算被动影响 70% 的加密版
cd "$(dirname "$0")"; export EX=$PWD/ex OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=1; PY=${PY:-python3}
( RATE=0.7 DIRS=48 OUT=fine $PY prepare_boxes.py 0 1 passive; RATE=0.4 $PY prepare_boxes.py 0 1 seen; RATE=0.9 $PY prepare_boxes.py 0 1 passive; RATE=0.55 $PY prepare_boxes.py 0 1 passive; RATE=0.75 $PY prepare_boxes.py 0 1 passive ) > logs/f0.log 2>&1 &
( RATE=0.8 $PY prepare_boxes.py 0 1 hidden; RATE=0.45 $PY prepare_boxes.py 0 1 hidden; RATE=0.1 $PY prepare_boxes.py 0 1 seen ) > logs/f1.log 2>&1 &
wait; touch FILL_END
