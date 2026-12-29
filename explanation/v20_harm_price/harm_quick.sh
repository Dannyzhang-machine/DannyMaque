#!/bin/bash
# bash harm_quick.sh OUT 秒数   64 副牌山、多取局面，到时间就停，已完成的块都留着
cd "$(dirname "$0")"; OUT=$1; unset MJ_GPU_SP_LIBRARY SPB_OWN; mkdir -p "$OUT"; echo $$ > "$OUT/pid"
timeout -k 20 $2 python3 -u harm_run.py run 0 2000 0,1 "$OUT" --all-actions --walls 1 --pre 32 --k 64 --origin 870000000 >> "$OUT/run.log" 2>&1; rc=$?
[ $rc = 124 ] || [ $rc = 0 ] && echo "$(date) rc $rc" > "$OUT/DONE" || echo "$(date) rc $rc" > "$OUT/FAILED"
