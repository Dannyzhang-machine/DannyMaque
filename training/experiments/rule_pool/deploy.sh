#!/bin/bash
# 在服务器上：bash deploy.sh。从 rl_threshold_20261223 复制训练代码，再覆盖本目录的改动，不动原目录。
set -euo pipefail
T=~/DannyMaque/training; D=$T/rule_pool_20261224; NEW=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$D/runs/init"
cp -r "$T/rl_threshold_20261223/mjselfplay" "$T/rl_threshold_20261223/mjeval" "$D/"
cp "$NEW"/mjselfplay/*.py "$D/mjselfplay/"
mkdir -p "$D/configs" "$D/tests"
cp "$NEW"/configs/*.json "$D/configs/"; cp "$NEW"/tests/*.py "$D/tests/"; cp "$NEW"/{run.sh,trial.sh,queue.sh,league.sh,extend.sh,check.py} "$D/"
cd "$D/runs/init"
ln -sfn ~/DannyMaque/models/policy/it240.pt it240.pt
for n in L+1 L+2 L-1 L-2; do
  for p in $T/v9_scoring_20261217/runs/v9 ~/DannyMaque/explanation/runs/d_elo_20261222/models_4080/runs/v9 ~/DannyMaque/explanation/v16_mahjong_space/models; do
    if [ -f "$p/$n/snapshots/it00200.pt" ]; then ln -sfn "$p/$n/snapshots/it00200.pt" "$n.pt"; break; fi
  done
done
sha256sum *.pt
