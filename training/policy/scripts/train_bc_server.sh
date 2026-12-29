#!/usr/bin/env bash
# π₀ 行为克隆服务器全流程。在 training/policy 目录执行；推荐后台启动：
#   nohup bash scripts/train_bc_server.sh > runs/train_bc_server.log 2>&1 &
# 前提：training/value 已有预处理数据（data/ 含 labels_v2.npz）与编译好的 mjvalue_rs。
# 一个进程、一条样本流同时训练配置里的各个变体（两张卡时一卡一个，老师模型放在最后一张卡上）：
#   CONFIG=configs/bc_b0_g.json  bc + awbc_g（V_g 加权，用仓库里定版的 V_g，现在就能跑）
#   CONFIG=configs/bc_b0.json    bc + awbc_gh（V_h 实力项加权：TEACHER，默认定版的 ../../models/value/vh_v2_20261016.pt）
# 环境变量：PY、CONFIG（默认 configs/bc_b0_g.json）、TEACHER、EPOCHS（默认按配置 3）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
TEACHER=${TEACHER:-../../models/value/vh_v2_20261016.pt}
CONFIG=${CONFIG:-configs/bc_b0_g.json}
RUN=runs/$(basename "$CONFIG" .json)
mkdir -p runs
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "== 1. 环境与前提"
$PY -c "import torch; print('torch', torch.__version__, 'GPU 数', torch.cuda.device_count()); assert torch.cuda.is_available()"
if grep -q '"skill"' "$CONFIG"; then
    [ -f "$TEACHER" ] || { echo "$CONFIG 需要 V_h：$TEACHER（git pull 拿到定版 V_h）"; exit 1; }
fi
[ -f ../../models/value/vg_v2_20261015.pt ] || { echo "缺少定版 V_g：git pull 拿到 models/value/vg_v2_20261015.pt"; exit 1; }
[ -f ../value/data/labels_v2.npz ] || { echo "缺少 ../value/data/labels_v2.npz：先在 training/value 生成（见 train_vg_server.sh 第 3 步）"; exit 1; }
[ -f ../value/mjvalue/mjvalue_rs.so ] || { echo "缺少 mjvalue_rs.so：先在 training/value 运行 bash scripts/build_rust.sh"; exit 1; }

stamp "== 2. 单元测试"
$PY -m unittest discover -s tests

stamp "== 3. 小样本跑通测试（40 步）"
rm -rf runs/_bc_check
$PY -m mjpolicy.train_bc --config "$CONFIG" --teacher "$TEACHER" --out-dir runs/_bc_check --max-steps 40 \
    --limit-train-games 3000 --set train.eval_games=200 train.eval_every_steps=20 train.log_every=10 train.warmup_steps=10
rm -rf runs/_bc_check

stamp "== 4. 主训练（日志 $RUN.log）"
extra=()
[ -n "${EPOCHS:-}" ] && extra=(--set train.epochs="$EPOCHS")
names=$($PY -c "import json,sys; print(' '.join(v['name'] for v in json.load(open(sys.argv[1]))['variants']))" "$CONFIG")
done_all=1; for n in $names; do [ -f "$RUN/$n/DONE" ] || done_all=0; done
if [ "$done_all" = 1 ]; then echo "已完成，跳过"; else
    $PY -m mjpolicy.train_bc --config "$CONFIG" --teacher "$TEACHER" --out-dir "$RUN" --resume "${extra[@]}" 2>&1 | tee -a "$RUN.log"
fi

stamp "== 5. 汇总与打包"
$PY - "$RUN" <<'PYEOF' | tee "$RUN/summary.md"
import json, sys
run = sys.argv[1]
rows = [json.loads(l) for l in open(f"{run}/metrics.jsonl", encoding="utf-8")]
print(f"# π₀ 行为克隆汇总（{run}，valid_select）\n")
print("| 变体 | 步数 | NLL | 命中 | 弃牌 | 鸣牌 | 立直 | 和牌 | 策略A（取最大） | 抽风率（人类） | 立直率 人类/π | 鸣牌率 人类/π |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
names = sorted({n for r in rows for n in r["valid"]})
for n in names:
    rs = [r for r in rows if n in r["valid"]]
    r = min(rs, key=lambda x: x["valid"][n]["nll"])
    v, bt, ar = r["valid"][n], r["valid"][n]["by_type"], r["valid"][n]["action_rate"]
    diag = (f"{v['greedy_adv']:+.4f} | {v['greedy_blunder']:.2%}（{v['human_blunder']:.2%}）" if "greedy_adv" in v else "— | —")
    print(f"| {n} | {r['step']} | {v['nll']:.4f} | {v['acc']:.3f} | {bt['discard']['acc']:.3f} | {bt['call']['acc']:.3f} | "
          f"{bt['riichi']['acc']:.3f} | {bt['agari']['acc']:.3f} | {diag} | "
          f"{ar['riichi']['human']:.3f}/{ar['riichi']['policy']:.3f} | {ar['call']['human']:.3f}/{ar['call']['policy']:.3f} |")
PYEOF
stamp_name=$(date '+%Y%m%d_%H%M')
tar czf "bc_results_${stamp_name}.tgz" "$RUN/summary.md" "$RUN.log" "$RUN/metrics.jsonl" "$RUN/run_meta.json" "$RUN"/*/best.pt
echo "结果包：training/policy/bc_results_${stamp_name}.tgz"
stamp "全部完成"
