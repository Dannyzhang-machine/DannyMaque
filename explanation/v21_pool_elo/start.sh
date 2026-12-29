#!/bin/bash
# 4080 上用：等训练到第 35 轮，再开循环赛，最后出排名。bash start.sh
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 SPB_WORKER_TIMEOUT=5400
unset MJ_GPU_SP_LIBRARY
PY=${PY:-python3}; O=../runs/pool_elo_20261225; T=../../training/rule_pool_20261224/runs/league_a
mkdir -p $O/logs
if [ "$1" = check ]; then exec $PY run.py check >> $O/logs/check.log 2>&1; fi
exec 9> $O/logs/lock; flock -n 9 || { echo already running; exit 1; }
grep -q "CHECK identical 480 of 480" $O/logs/check.log || { echo "no parity check"; exit 1; }
echo "$(date '+%F %T') 等训练结束"
while [ ! -f $T/DONE_35 ]; do
  pgrep -f "^bash (league|extend).sh .* runs/league_a " > /dev/null || { sleep 60; [ -f $T/DONE_35 ] && break; echo "$(date '+%F %T') 训练没到 35 轮就停了"; touch $O/FAILED; exit 1; }
  sleep 20
done
sleep 30
for i in 1 2 3; do $PY run.py main >> $O/logs/main.log 2>&1 && { $PY rank.py $O > $O/rank.txt 2>&1; echo "$(date '+%F %T') 完成"; exit 0; }; echo "$(date '+%F %T') 第 $i 次失败"; sleep 60; done
touch $O/FAILED
