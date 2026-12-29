#!/usr/bin/env bash
# 运气修正档位试跑（只需要跑一次，或换了 V_g 之后再跑）。在 training/selfplay 目录执行：
#   nohup bash scripts/eval_pilot.sh > runs/eval_pilot.log 2>&1 &
# 1. 关闭运气修正打 PLAY_HOURS 小时（默认 0.33），挑战者 rl_v1 与 π₀，保留牌谱；同时得到"只对局"时的速度
# 2. 在这批牌谱上用几种档位做运气修正（mjeval.pilot），比较方差缩小倍数、编码成本和效率
# 结果在 runs/eval/pilot/pilot.md：把效率最高的档位写进 configs/eval/default.json 的 luck（效率 ≤ 1 就关掉运气修正）。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
OUT=${OUT:-runs/eval/pilot}
PLAY_HOURS=${PLAY_HOURS:-0.33}
MODES=${MODES:-f1k4d16,f0k4d8,f0k2d8,f-1k4d8,f-1k8d16,f8k0d16,f0k4d8c}
GAMES=${GAMES:-300}
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "== 1. 关闭运气修正的对局（保留牌谱）"
$PY - <<'PYEOF'
import json
cfg = json.load(open("configs/eval/default.json", encoding="utf-8"))
cfg["luck"] = cfg.get("luck", {}) | {"enabled": False}
cfg["resources"] = cfg.get("resources", {}) | {"keep_logs": True}
json.dump(cfg, open("runs/_eval_pilot.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
PYEOF
if [ -d "$OUT/logs" ] && [ -f "$OUT/summary.json" ]; then
    stamp "已有牌谱（$OUT/logs），跳过对局"
else
    $PY -m mjeval.run --config runs/_eval_pilot.json --out "$OUT" --challenger pi0_ch=policy:../../models/policy/pi0_bc_20261016.pt \
        --hours "$PLAY_HOURS"
fi

stamp "== 2. 档位对比（每个格式、每个挑战者取 $GAMES 局）"
# 每个档位一个进程：2026-10-24 4080 上第一个档位跑完后进程段错误（本机复现不了），拆开后崩了只丢那一个档位。
# 崩溃的档位记在 $OUT/pilot_failed.txt，campaign_panel.sh 据此决定关掉运气修正。
rm -f "$OUT/pilot_failed.txt"
for m in ${MODES//,/ }; do
    if $PY -c "import json, sys; sys.exit(0 if '$m' in json.load(open('$OUT/pilot.json')) else 1)" 2>/dev/null; then
        stamp "档位 $m 已有结果，跳过"; continue
    fi
    $PY -m mjeval.pilot --out "$OUT" --modes "$m" --games "$GAMES" --reference rl_v1         || { stamp "档位 $m 失败（退出码 $?）"; echo "$m" >> "$OUT/pilot_failed.txt"; }
done
stamp "完成：$OUT/pilot.md"
