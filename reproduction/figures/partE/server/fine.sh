#!/bin/bash
# 成图的四格：同一算法，方向加密一倍，轮廓更平滑。写 fine/
cd "$(dirname "$0")"; export EX=$PWD/ex OMP_NUM_THREADS=2 DIRS=48 OUT=fine PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0; PY=${PY:-python3}
RATE=1 $PY prepare_boxes.py 0 1 passive; RATE=0.4 $PY prepare_boxes.py 0 1 seen; RATE=0.7 $PY prepare_boxes.py 0 1 seen; RATE=0.7 $PY prepare_boxes.py 0 1 hidden; touch FINE_DONE
