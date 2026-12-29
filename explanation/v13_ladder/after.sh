#!/bin/bash
# Waits for the matches, then replays the black box with peers and writes the summary.
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}; R=../runs/v13_ladder; L=$R/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=5
until grep -q "play finished" $L/done.log; do sleep 20; done
[ "$(ls $R/play/*.json | wc -l)" = 672 ] || { echo "$(date) play incomplete" >> $L/done.log; exit 1; }
for k in 0 1 2 3; do $PY probe.py $((k*6)) $((k*6+6)) $((k%2)) > $L/probe_$k.log 2>&1 & sleep 6; done; wait
$PY report.py > $L/report.log 2>&1
$PY residual.py test 0 > $L/residual_test.log 2>&1
echo "$(date) all finished" >> $L/done.log
