#!/bin/bash
# Second round: where the remaining gap comes from. Resumable. GPU 0 only, GPU 1 is left to sp_batch timing runs.
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}; L=../runs/v13_ladder/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=3
quiet=0; for i in $(seq 1 120); do pgrep -f "bench.py|sp_batch_20261222" >/dev/null && quiet=0 || quiet=$((quiet+1)); [ $quiet -ge 6 ] && break; sleep 10; done
echo "$(date) where started" >> $L/done.log
for k in 0 1 2 3; do $PY where.py play $((k*24)) $((k*24+24)) 0 > $L/where_$k.log 2>&1 & sleep 5; done; wait
[ "$(ls ../runs/v13_ladder/where/*_*.json | wc -l)" = 384 ] || { echo "$(date) where incomplete" >> $L/done.log; exit 1; }
$PY where.py report > $L/where_report.log 2>&1
echo "$(date) where finished" >> $L/done.log
