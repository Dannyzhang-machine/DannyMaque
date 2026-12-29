#!/bin/bash
# bash pilot.sh PYTHON HOST LO HI OUT [options for space.py]
set -euo pipefail
cd "$(dirname "$0")"
PY=$1
HOST=$2
LO=$3
HI=$4
OUT=$5
shift 5
export SPB_DEPTH=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset MJ_GPU_SP_LIBRARY
if [[ "$HOST" == 70 ]]; then
    export SPB_PRECAST=0 SPB_SHARED_STREAM=1
fi
mkdir -p "$OUT"
"$PY" -u space.py run "$LO" "$HI" "${SPB_GPUS:-0,1}" "$OUT" "$@" 2>&1 | tee -a "$OUT/pipeline.log"
printf '%s completed [%s, %s)\n' "$(date)" "$LO" "$HI" >> "$OUT/DONE"
