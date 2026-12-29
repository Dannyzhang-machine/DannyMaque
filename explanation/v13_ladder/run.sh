#!/bin/bash
# usage: run.sh record|play BLOCKS [procs per card]. Resumable: finished blocks are skipped.
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
MODE=$1; N=$2; P=${3:-2}; T=$((2*P)); L=../runs/v13_ladder/logs; mkdir -p $L
export RAYON_NUM_THREADS=$((20/T)) OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for ((k=0;k<T;k++)); do
  nohup $PY ladder.py $MODE --lo $((k*N/T)) --hi $(((k+1)*N/T)) --gpu $((k%2)) > $L/${MODE}_$k.log 2>&1 &
  echo $! >> $L/pids; sleep 6
done
wait
echo "$(date) $MODE finished" >> $L/done.log
