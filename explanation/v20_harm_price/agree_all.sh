#!/bin/bash
# bash agree_all.sh OUT DEADLINE_EPOCH   先等 E 图的补算结束，再每段 40 块，到点前不再开新段
cd "$(dirname "$0")"; OUT=$1; END=$2; until ls ~/DannyMaque/figures_partE/FLAG_DONE ~/DannyMaque/figures_partE/FLAG_FAILED 2>/dev/null | grep -q FLAG && ! pgrep -f price_small.py > /dev/null; do sleep 5; done
unset MJ_GPU_SP_LIBRARY SPB_OWN; mkdir -p "$OUT"; echo $$ > "$OUT/pid"; bad=0
for ((r=0;r<60;r++)); do left=$((END-$(date +%s))); [ $left -lt 1800 ] && break
  timeout -k 20 $((left-120)) ~/.conda/envs/mypython/bin/python -u agree_run.py run $((r*40)) $((r*40+40)) 0,1 "$OUT" --all-actions --walls 1 --pre 16 --k 64 --origin 880000000 >> "$OUT/run.log" 2>&1; rc=$?
  echo "$(date) 段 $r rc $rc 块 $(ls "$OUT"/[0-9]*.npz | wc -l)" >> "$OUT/progress.log"; [ $rc = 0 ] || { bad=$((bad+1)); [ $bad -ge 3 ] && { touch "$OUT/FAILED"; exit 1; }; r=$((r-1)); }
done; echo "$(date)" >> "$OUT/DONE"
