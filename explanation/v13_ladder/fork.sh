#!/bin/bash
# Continuations from positions where the black box and the rule differ. Resumable, finished blocks are skipped.
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}; R=../runs/v13_ladder; L=$R/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=3
echo "$(date) fork started" >> $L/done.log
for k in 0 1 2 3 4 5 6 7; do $PY fork.py run $((k*12)) $((k*12+12)) $((k%2)) > $L/fork_$k.log 2>&1 & sleep 4; done; wait
[ "$(ls $R/fork/[0-9]*.npz | wc -l)" = 96 ] || { echo "$(date) fork incomplete" >> $L/done.log; exit 1; }
$PY fork.py report > $L/fork_report.log 2>&1
echo "$(date) fork finished" >> $L/done.log
