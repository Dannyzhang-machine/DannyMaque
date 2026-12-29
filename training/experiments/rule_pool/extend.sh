#!/bin/bash
# 不打断在跑的训练，等它跑完再加轮次：bash extend.sh PY OUT 新目标 [--seed N --walls N]
# runs/STOP 存在时不再续。
cd "$(dirname "$0")"; PY=$1; OUT=$2; TARGET=$3
while pgrep -f "^bash league.sh $PY $OUT " >/dev/null; do sleep 10; done
[ -e runs/STOP ] && exit 76
exec bash league.sh "$@"
