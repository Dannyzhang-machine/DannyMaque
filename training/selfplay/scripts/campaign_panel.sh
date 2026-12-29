#!/usr/bin/env bash
# 系统测试，4080 节点（docs/design/system-test-202610.md）：运气修正档位试跑 → 面板评估 → 场况模型诊断 → 打包。
# issue #9 的评估跑完、rl_v2 的 4 个快照（it00250/00500/00750/01000）已拷到 runs/rl_v2_snapshots/ 之后，在 training/selfplay 目录执行：
#   nohup bash scripts/campaign_panel.sh > runs/campaign_panel.log 2>&1 &
# 中断后重跑同一命令即续跑。环境变量：PY、HOURS（面板时间，默认读配置 20 小时）。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
OUT=runs/campaign
mkdir -p "$OUT"
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "== 1. 前提"
if pgrep -f "mjeval.run" > /dev/null; then echo "还有评估在跑（issue #9）：等它跑完再运行本脚本"; exit 1; fi
LAST=$(ls runs/rl_v2_snapshots/it*.pt | sort | tail -1)
for it in 00250 00500 00750; do [ -f "runs/rl_v2_snapshots/it$it.pt" ] || { echo "缺少 runs/rl_v2_snapshots/it$it.pt"; exit 1; }; done
[ "$LAST" = "runs/rl_v2_snapshots/it01000.pt" ] || echo "注意：最后一个快照是 $LAST（不是 it01000），面板里 v2_it1000 用它"
for f in ../../models/baselines/mortal_s42/s42-inference.pth ../../software/Model/checkpoint/model_bestpoint_danny.pth; do
    [ -f "$f" ] || { echo "缺少 $f（从 3090 Ti 那台按同样路径拷过来）"; exit 1; }
done

stamp "== 2. 运气修正档位试跑（约 40 分钟，只跑一次）"
if [ ! -f runs/eval/pilot/PILOT_DONE ]; then
    GAMES=${PILOT_GAMES:-100} MODES=${PILOT_MODES:-f0k4d8,f-1k4d8,f0k2d8,f-1k8d16} bash scripts/eval_pilot.sh
    touch runs/eval/pilot/PILOT_DONE
fi
$PY - "$LAST" "$OUT" <<'PYEOF'
import json, sys
last, out = sys.argv[1:3]
from mjeval.pilot import parse_mode
import os
pilot = json.load(open("runs/eval/pilot/pilot.json", encoding="utf-8")) if os.path.exists("runs/eval/pilot/pilot.json") else {}
cfg = json.load(open("configs/eval/campaign_panel.json", encoding="utf-8"))
cfg["challengers"]["v2_it1000"] = f"policy:{last}"
import os
failed = open("runs/eval/pilot/pilot_failed.txt").read().split() if os.path.exists("runs/eval/pilot/pilot_failed.txt") else []
best = max(pilot.items(), key=lambda kv: kv[1].get("efficiency", 0.0)) if pilot else ("无", {})
if failed:
    # 运气修正的编码 / 打分在这台机器上崩过：正式面板也走同一段代码，为了让 20 小时的面板一定跑完，关掉运气修正
    cfg["luck"]["enabled"] = False
    print(f"运气修正试跑中这些档位崩溃：{failed}，正式面板关闭运气修正")
elif best[1].get("efficiency", 0.0) > 1.0:
    cfg["luck"] |= parse_mode(best[0])
    print(f"运气修正档位：{best[0]}（效率 {best[1]['efficiency']:.2f}）")
else:
    cfg["luck"]["enabled"] = False
    print(f"运气修正不划算（最好的 {best[0]} 效率 {best[1].get('efficiency')}），关闭")
json.dump(cfg, open(f"{out}/campaign_panel.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
PYEOF

stamp "== 3. 面板评估（含场况模型诊断与打包）"
CONFIG="$OUT/campaign_panel.json" OUT="$OUT/panel" TAG=panel bash scripts/eval_server.sh
stamp "全部完成"
