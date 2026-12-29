#!/bin/bash
# bash harm_all.sh OUT DEADLINE_EPOCH   每段 40 块，到点前不再开新段，可重跑续上。正常结束写 DONE，三次出错写 FAILED
cd "$(dirname "$0")"; OUT=$1; END=$2; unset MJ_GPU_SP_LIBRARY SPB_OWN; mkdir -p "$OUT"; echo $$ > "$OUT/pid"; bad=0
for ((r=0;r<60;r++)); do left=$((END-$(date +%s))); [ $left -lt 2400 ] && break
  timeout -k 20 $((left-120)) python3 -u harm_run.py run $((r*40)) $((r*40+40)) 0,1 "$OUT" --all-actions --walls 1 --pre 16 --k 512 --origin 860000000 >> "$OUT/run.log" 2>&1; rc=$?
  echo "$(date) 段 $r rc $rc 块 $(ls "$OUT"/[0-9]*.npz | wc -l)" >> "$OUT/progress.log"; [ $rc = 0 ] || { bad=$((bad+1)); [ $bad -ge 3 ] && { touch "$OUT/FAILED"; exit 1; }; r=$((r-1)); }
done; echo "$(date)" >> "$OUT/DONE"
