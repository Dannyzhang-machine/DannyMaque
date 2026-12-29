#!/usr/bin/env bash
# 场况模型的优势校准诊断（人类验证集，单卡即可）。在 training/selfplay 目录执行：
#   nohup bash scripts/calibrate_server.sh > runs/calibrate.log 2>&1 &
# 结果：runs/calibrate/calibrate.md（三张表：按动作类别、攻守分档、按巡目的预测 A 五分位）与 calibrate.json，并打包。
# 前提：training/value/data（预处理数据与 labels_v2.npz，与训练 V_g / V_h 用的是同一份）、mjvalue_rs、定版 V_g / V_h、GRP 数据。
# 环境变量：PY、GAMES（默认 20000 场 valid_select，每场全部局 × 四个座位）、LAM（默认 0.8）、THREADS（默认 CPU 核数 − 1）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
GAMES=${GAMES:-20000}
LAM=${LAM:-0.8}
THREADS=${THREADS:-$(( $(nproc) > 2 ? $(nproc) - 1 : 1 ))}
mkdir -p runs
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "== 1. 环境与前提"
$PY -c "import torch; print('torch', torch.__version__, 'GPU', torch.cuda.get_device_name(0)); assert torch.cuda.is_available()"
[ -f ../value/mjvalue/mjvalue_rs.so ] || { echo "缺少 mjvalue_rs.so：先在 training/value 运行 bash scripts/build_rust.sh"; exit 1; }
for f in ../../models/value/vg_v2_20261015.pt ../../models/value/vh_v2_20261016.pt ../value/data/labels_v2.npz \
         ../value/data/games_valid_select.bin ../grp/data/grp_v1.npz; do
    [ -f "$f" ] || { echo "缺少 $f"; exit 1; }
done

stamp "== 2. 小样本跑通（50 场）"
$PY -m mjselfplay.calibrate --games 50 --threads "$THREADS" --out runs/_calibrate_check > /dev/null
rm -rf runs/_calibrate_check

stamp "== 3. 诊断：$GAMES 场，GAE λ=$LAM"
$PY -m mjselfplay.calibrate --games "$GAMES" --lam "$LAM" --threads "$THREADS" --out runs/calibrate

stamp "== 4. 打包"
name="calibrate_results_$(date '+%Y%m%d_%H%M').tgz"
tar czf "$name" runs/calibrate/calibrate.md runs/calibrate/calibrate.json
echo "结果包：training/selfplay/$name"
stamp "全部完成"
