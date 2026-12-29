#!/usr/bin/env bash
# 服务器上的评估（mjeval，4080 那台）：对手面板 + 分座位摸牌流 + 运气修正，按时间预算跑，可续跑。在 training/selfplay 目录执行：
#   nohup bash scripts/eval_server.sh > runs/eval_server.log 2>&1 &
# 环境变量：
#   PY           python（默认 python3）
#   CONFIG       评估配置（默认 configs/eval/default.json）
#   OUT          输出目录（默认 runs/eval/main）。同一个目录里后加的挑战者与已有结果用同一组牌山，可直接配对比较
#   CHALLENGERS  空格分隔的 名字=policy:<路径>，追加到配置里的挑战者（例如 rl_v2_it500=policy:runs/rl_v2/snapshots/xxx.pt）
#   REFERENCE    配对比较的参照（默认读配置：rl_v1）
#   HOURS        时间预算（默认读配置：3 小时）
#   TAG          结果包名里的节点标记（默认 node）
# 中断后重跑同一命令即续跑（已写出的块跳过）。汇总每分钟更新在 $OUT/summary.md。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
CONFIG=${CONFIG:-configs/eval/default.json}
OUT=${OUT:-runs/eval/main}
TAG=${TAG:-node}
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "== 1. 环境与前提"
$PY -c "import torch; print('torch', torch.__version__, 'GPU 数', torch.cuda.device_count()); assert torch.cuda.is_available()"
$PY -c "import sys; sys.path.insert(0, '.'); from mjselfplay import load_libriichi; assert hasattr(load_libriichi().arena, 'Table')" 2>/dev/null \
    || { stamp "编译补丁版 libriichi"; bash scripts/build_libriichi.sh; }
$PY -c "import sys; sys.path.insert(0, '../value'); from mjvalue import load_ext; assert hasattr(load_ext(), 'luck_game')" 2>/dev/null \
    || { stamp "编译 mjvalue_rs（运气修正的编码）"; (cd ../value && bash scripts/build_rust.sh); }
CHAMP=../../models/baselines/mortal_community/mortal_582500.pth
CHAMP_SHA=738e0d6e3c0ce9671629554ad39abd147d2ffbac676e80b194c83f2acc0fea20
echo "$CHAMP_SHA  $CHAMP" | sha256sum -c - || { echo "Mortal 582500 缺失或 SHA-256 不对，见 models/baselines/README.md"; exit 1; }
args=()
for c in ${CHALLENGERS:-}; do
    path=${c#*=}; path=${path#*:}
    [ -f "$path" ] || { echo "缺少挑战者模型 $path"; exit 1; }
    args+=(--challenger "$c")
done
[ -n "${REFERENCE:-}" ] && args+=(--reference "$REFERENCE")
[ -n "${HOURS:-}" ] && args+=(--hours "$HOURS")

stamp "== 2. 小样本跑通（每个格式 1 块，块大小 1，不保留结果）"
rm -rf runs/_eval_check
$PY - "$CONFIG" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
cfg["seeds"] = {"start": 1, "block": 1}
cfg["luck"] = cfg.get("luck", {}) | {"full_max_shanten": -1, "k_other": 1, "k_deal": 1}
cfg["resources"] = cfg.get("resources", {}) | {"play_threads": 1, "encode_threads": 2}
json.dump(cfg, open("runs/_eval_check.json", "w", encoding="utf-8"), ensure_ascii=False)
PYEOF
nf=$($PY -c "import json; print(sum(1 for f in json.load(open('runs/_eval_check.json'))['formats'] if f.get('share', 0) > 0))")
$PY -m mjeval.run --config runs/_eval_check.json --out runs/_eval_check "${args[@]}" --max-units "$nf" --hours 0.5
rm -rf runs/_eval_check runs/_eval_check.json

stamp "== 3. 正式评估（汇总随时更新在 $OUT/summary.md）"
$PY -m mjeval.run --config "$CONFIG" --out "$OUT" "${args[@]}"
$PY -m mjeval.diag --out "$OUT" > /dev/null

stamp "== 4. 打包（汇总、每块结果、诊断；不含牌谱）"
name="eval_results_${TAG}_$(date '+%Y%m%d_%H%M').tgz"
tar czf "$name" "$OUT/summary.md" "$OUT/summary.json" "$OUT/value_diag.md" "$OUT/run_config.json" \
    $(cd "$OUT" && find parts -name '*.json' -o -name '*.diag.npz' | sed "s|^|$OUT/|")
echo "结果包：training/selfplay/$name"
stamp "全部完成"
