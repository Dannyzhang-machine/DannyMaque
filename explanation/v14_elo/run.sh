#!/bin/bash
# bash run.sh {main|check|time}
cd "$(dirname "$0")"
export SPB_PRECAST=0 SPB_SHARED_STREAM=1 SPB_DEPTH=2 SPB_WORKER_TIMEOUT=5400
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset MJ_GPU_SP_LIBRARY
exec python3 -u run.py "$1"
