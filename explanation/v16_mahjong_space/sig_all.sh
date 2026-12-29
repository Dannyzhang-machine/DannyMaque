#!/bin/bash
# bash sig_all.sh OUT DEADLINE_EPOCH   七个模型轮流，每轮各 40 块，到点前不再开新的一段，随时停下各模型数据量都相近。可重跑续上
cd "$(dirname "$0")"; OUT=$1; END=$2; export SPB_DEPTH=2; unset MJ_GPU_SP_LIBRARY SPB_OWN; mkdir -p "$OUT"; echo $$ > "$OUT/pid"
for ((r=0;r<12;r++)); do for f in L0 L-3 L+3 L-1 L+1 L-2 L+2; do
  left=$((END-$(date +%s))); [ $left -lt 1620 ] && { echo "$(date) stop before round $r $f" | tee -a "$OUT/DONE"; exit 0; }
  mkdir -p "$OUT/$f"; echo "$(date) start round $r $f" >> "$OUT/progress.log"
  SPB_FOCAL=$f timeout -k 20 $((left-300)) ~/.conda/envs/mypython/bin/python -u sig_run.py run $((r*40)) $((r*40+40)) 0,1 "$OUT/$f" --walls 4 --pre 48 --keep 8 --k 32 --origin 790000000 >> "$OUT/$f/run.log" 2>&1; rc=$?
  echo "$(date) end round $r $f rc $rc blocks $(ls "$OUT/$f"/[0-9]*.npz 2>/dev/null | wc -l)" >> "$OUT/progress.log"
  [ $rc = 0 ] || { echo "$(date) round $r $f rc $rc" >> "$OUT/FAILED"; [ $(wc -l < "$OUT/FAILED") -ge 3 ] && exit 1; }
done; done; echo "$(date) all rounds" >> "$OUT/DONE"
