#!/usr/bin/env bash
# 系统测试，3090 Ti 节点（docs/design/system-test-202610.md）：源牌局 → 决策层面 → 分歧点推演 → critic 校准诊断 → 打包。
# rl_v2 跑完之后、在 training/selfplay 目录执行：
#   nohup bash scripts/campaign_probe.sh > runs/campaign_probe.log 2>&1 &
# 中断后重跑同一命令即续跑（每一步已有的结果跳过）。环境变量：
#   PY             python（默认 python3）
#   SOURCE_HOURS   源牌局的时间（默认 0.5 小时）
#   ROLLOUT_HOURS  推演的时间（默认 14 小时）
#   CAL_GAMES      critic 校准诊断用的人类牌局数（默认 5000；0 = 跳过）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
OUT=runs/campaign
SOURCE_HOURS=${SOURCE_HOURS:-0.5}
ROLLOUT_HOURS=${ROLLOUT_HOURS:-14}
CAL_GAMES=${CAL_GAMES:-5000}
NGPU=$($PY -c "import torch; print(torch.cuda.device_count())")
THREADS=$(( $(nproc) / (NGPU > 0 ? NGPU : 1) ))
mkdir -p "$OUT"
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "== 1. 环境与前提"
if pgrep -f mjselfplay.train_rl > /dev/null; then echo "rl_v2 还在训练：等它跑完再运行本脚本"; exit 1; fi
$PY -c "import torch; print('torch', torch.__version__, 'GPU 数', torch.cuda.device_count()); assert torch.cuda.is_available()"
$PY -c "import sys; sys.path.insert(0, '.'); from mjselfplay import load_libriichi; assert hasattr(load_libriichi().arena, 'KyokuSim')" 2>/dev/null \
    || { stamp "编译补丁版 libriichi"; bash scripts/build_libriichi.sh; }
$PY -c "import sys; sys.path.insert(0, '../value'); from mjvalue import load_ext; assert hasattr(load_ext(), 'luck_game')" 2>/dev/null \
    || { stamp "编译 mjvalue_rs"; (cd ../value && bash scripts/build_rust.sh); }
for f in ../../models/baselines/mortal_community/mortal_582500.pth ../../models/baselines/mortal_s42/s42-inference.pth \
         ../../software/Model/checkpoint/model_bestpoint_danny.pth; do
    [ -f "$f" ] || { echo "缺少 $f"; exit 1; }
done
# rl_v2 最后一个快照与在线重训后的场况模型（按实际存在的文件）
LAST=$(ls runs/rl_v2/snapshots/it*.pt | sort | tail -1)
VG_RL=$(ls runs/rl_v2/critics/vg_it*.pt 2>/dev/null | sort | tail -1 || true)
VH_RL=$(ls runs/rl_v2/critics/vh_it*.pt 2>/dev/null | sort | tail -1 || true)
echo "rl_v2 最后快照：$LAST；在线重训的场况模型：${VG_RL:-无} ${VH_RL:-无}"
for it in 00250 00500 00750; do [ -f "runs/rl_v2/snapshots/it$it.pt" ] || { echo "缺少 runs/rl_v2/snapshots/it$it.pt"; exit 1; }; done
$PY - "$LAST" "${VG_RL:-}" "${VH_RL:-}" "$OUT" <<'PYEOF'
import json, sys
last, vg, vh, out = sys.argv[1:5]
for name in ("campaign_source", "campaign_probe"):
    cfg = json.load(open(f"configs/eval/{name}.json", encoding="utf-8"))
    text = json.dumps(cfg, ensure_ascii=False).replace("runs/rl_v2/snapshots/it01000.pt", last)
    cfg = json.loads(text)
    if name == "campaign_probe":
        cfg["decisions"]["critics"]["vg_rl"] = vg or None
        cfg["decisions"]["critics"]["vh_rl"] = vh or None
    json.dump(cfg, open(f"{out}/{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PYEOF

stamp "== 2. 源牌局（${SOURCE_HOURS} 小时，保留牌谱）"
if [ ! -f "$OUT/source/DONE" ]; then
    $PY -m mjeval.run --config "$OUT/campaign_source.json" --out "$OUT/source" --hours "$SOURCE_HOURS"
    touch "$OUT/source/DONE"
fi

stamp "== 3. 决策层面（每张卡一个进程）"
if [ ! -f "$OUT/probe/decisions.md" ]; then
    pids=()
    for ((g = 0; g < NGPU; g++)); do
        $PY -m mjeval.decisions encode --eval "$OUT/source" --config "$OUT/campaign_probe.json" --out "$OUT/probe" \
            --device "cuda:$g" --threads "$THREADS" --shard "$g/$NGPU" &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    $PY -m mjeval.decisions summarize --config "$OUT/campaign_probe.json" --out "$OUT/probe"
fi

stamp "== 4. 推演（${ROLLOUT_HOURS} 小时，每张卡一个进程）"
if [ ! -f "$OUT/probe/ROLLOUT_DONE" ]; then
    pids=()
    for ((g = 0; g < NGPU; g++)); do
        RAYON_NUM_THREADS=$THREADS $PY -m mjeval.rollout --probe "$OUT/probe" --config "$OUT/campaign_probe.json" \
            --device "cuda:$g" --shard "$g/$NGPU" --hours "$ROLLOUT_HOURS" &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    touch "$OUT/probe/ROLLOUT_DONE"
fi

stamp "== 5. critic 校准诊断（人类验证集 $CAL_GAMES 场）"
if [ "$CAL_GAMES" -gt 0 ] && [ ! -f "$OUT/probe/calibrate.md" ]; then
    if $PY -m mjselfplay.calibrate --games "$CAL_GAMES" --threads "$(nproc)" --out "$OUT/calibrate"; then
        cp "$OUT/calibrate/calibrate.md" "$OUT/calibrate/calibrate.json" "$OUT/probe/"
    else
        echo "校准诊断失败（不影响其余结果），把上面的报错贴到 issue 里"
    fi
fi

stamp "== 6. 本机汇总预览与打包"
$PY -m mjeval.campaign --probe "$OUT/probe" --config "$OUT/campaign_probe.json" \
    --metrics rl_v2=runs/rl_v2/metrics.jsonl $( [ -f runs/rl_gae/metrics.jsonl ] && echo --metrics rl_gae=runs/rl_gae/metrics.jsonl ) \
    --out "$OUT/probe/report_probe.md" > /dev/null
name="campaign_probe_$(date '+%Y%m%d_%H%M').tgz"
tar czf "$name" "$OUT/campaign_probe.json" "$OUT/source/summary.md" "$OUT/source/summary.json" \
    "$OUT/probe/games.json" "$OUT/probe/decisions" "$OUT/probe/decisions.md" "$OUT/probe/decisions.json" \
    "$OUT/probe/rollout_positions.npz" "$OUT/probe/rollout" "$OUT/probe/report_probe.md" \
    $( [ -f "$OUT/probe/calibrate.md" ] && echo "$OUT/probe/calibrate.md $OUT/probe/calibrate.json" ) \
    runs/rl_v2/metrics.jsonl $( [ -f runs/rl_gae/metrics.jsonl ] && echo runs/rl_gae/metrics.jsonl )
echo "结果包：training/selfplay/$name（$(du -h "$name" | cut -f1)）"
stamp "全部完成"
