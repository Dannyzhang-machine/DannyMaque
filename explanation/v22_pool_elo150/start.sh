#!/bin/bash
# 4080 上用：等训练到第 150 轮，先核对快版引擎与原引擎逐场一致，再开循环赛，最后出排名。
# setsid nohup bash start.sh > ../runs/pool_elo150_20261227/logs/start.log 2>&1 < /dev/null &    断线、关机都不影响；中断后重跑同一条命令即续跑
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 SPB_WORKER_TIMEOUT=7200
unset MJ_GPU_SP_LIBRARY
PY=${PY:-python3}; O=../runs/pool_elo150_20261227; T=../../train/runs/league
mkdir -p $O/logs
exec 9> $O/logs/lock; flock -n 9 || { echo already running; exit 1; }
say() { echo "$(date '+%F %T') $*"; }
say 等训练到第 150 轮
while [ ! -f $T/DONE_150 ]; do
  pgrep -f "^bash league.sh .* runs/league_a 150 " > /dev/null || { sleep 60; [ -f $T/DONE_150 ] && break; say 训练没到 150 轮就停了; touch $O/FAILED; exit 1; }
  sleep 20
done
sleep 30
for i in 1 2 3; do
  grep -q "CHECK identical 480 of 480" $O/logs/check.log 2>/dev/null && break
  say 核对引擎; $PY run.py check >> $O/logs/check.log 2>&1; sleep 5
done
grep -q "CHECK identical 480 of 480" $O/logs/check.log || { say 引擎核对没通过，不开赛; touch $O/FAILED; exit 1; }
say 开赛
for i in 1 2 3; do $PY run.py main >> $O/logs/main.log 2>&1 && { $PY rank.py $O > $O/rank.txt 2>&1 || { say 排名程序出错; touch $O/FAILED; exit 1; }; say 完成; exit 0; }; say "第 $i 次失败"; sleep 60; done
touch $O/FAILED; exit 1
