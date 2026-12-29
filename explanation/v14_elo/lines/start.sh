#!/bin/bash
# bash start.sh <小时>：第一次启动时定下停止派批的时刻，之后重启沿用
cd "$(dirname "$0")"; O=../../runs/d_elo_lines_20261224; L=$O/logs
exec 9> $L/lock; flock -n 9 || { echo already running; exit 1; }
grep -q "CHECK identical 480 of 480" $L/test.log || { echo "no parity check"; exit 1; }
[ -f $O/deadline ] || python3 -c "import time;print(time.time()+3600*$1)" > $O/deadline
for i in 1 2 3; do bash run.sh main >> $L/main.log 2>&1 && exit 0; echo "$(date) attempt $i failed" >> $L/main.log; sleep 60; done
echo "$(date)" > $O/FAILED
