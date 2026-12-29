#!/bin/bash
# Finishes the free arm. Resumable. Block 0 is also replayed into free_check to confirm it reproduces.
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}; R=../runs/v13_ladder; L=$R/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=3
echo "$(date) free started" >> $L/done.log
$PY free.py play 0 1 1 free_check > $L/free_check.log 2>&1 &
for k in 0 1 2 3; do $PY free.py play $((k*24)) $((k*24+24)) $((k%2)) > $L/free_$k.log 2>&1 & sleep 3; done; wait
[ "$(ls $R/where/*_free.json | wc -l)" = 96 ] || { echo "$(date) free incomplete" >> $L/done.log; exit 1; }
$PY - <<'P' >> $L/free_check.log 2>&1
import json
a, b = [json.load(open(f'../runs/v13_ladder/{d}/0000_free.json'))['matches'] for d in ('where', 'free_check')]
print('block 0 reproduced', a == b, 'same ranks', sum(x['rank'] == y['rank'] for x, y in zip(a, b)), 'of', len(a))
P
$PY free.py report > $L/free_report.log 2>&1
echo "$(date) free finished" >> $L/done.log
