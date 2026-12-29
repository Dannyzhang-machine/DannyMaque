#!/usr/bin/env bash
# v2 第二步：自身视角模型 V_h / Q_h（目标为冻结的 V_g）。在 training/value 目录执行；推荐后台启动：
#   bash scripts/start_nohup.sh sv         # 后台运行，日志在 runs/train_sv_server.log
# 前提：第一步 V_g 已跑完并通过检查（runs/vg_main/DONE 与 best.pt）。本脚本开头自动检查 V_g 是否达标，
#       不达标直接退出；确认要强行继续时用 FORCE=1。
# 步骤：环境检查 → 检查 Rust 扩展 → 检查 V_g → 单元测试 → 小样本跑通测试
#       → 主训练（B1 + 猜手牌，4 epoch）→ 对照（B1 不猜手牌、B0 + 猜手牌，各 1 epoch）→ 汇总打包
# 任一步失败立即退出。重复执行会跳过已完成的步骤，未完成的训练从 last.pt 续训。
# 环境变量：NPROC（卡数，默认全部 GPU）、PY、TEACHER（默认 runs/vg_main/best.pt）、MAIN_EPOCHS（默认 4）、
#          SKIP_ABLATION=1 只跑主训练、FORCE=1 跳过 V_g 达标检查
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
NGPU=$(n=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU"); echo $(( n > 0 ? n : 1 )))
NPROC=${NPROC:-$NGPU}
TEACHER=${TEACHER:-runs/vg_main/best.pt}
MAIN_EPOCHS=${MAIN_EPOCHS:-4}
mkdir -p runs
stamp() { echo "[$(date '+%F %T')] $*"; }

launch() {  # launch <配置> <输出目录> [额外参数...]
    local cfg=$1 out=$2; shift 2
    if [ "$NPROC" -gt 1 ]; then
        torchrun --standalone --nproc_per_node="$NPROC" -m mjvalue.train_sv --config "$cfg" --teacher "$TEACHER" --out-dir "$out" "$@"
    else
        $PY -m mjvalue.train_sv --config "$cfg" --teacher "$TEACHER" --out-dir "$out" "$@"
    fi
}

stamp "== 1. 环境检查"
$PY - <<'PYEOF'
import shutil, torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "GPU 数", torch.cuda.device_count())
assert torch.cuda.is_available(), "没有可用 GPU"
print("磁盘可用", shutil.disk_usage(".").free // 2**30, "GB")
PYEOF

stamp "== 2. Rust 扩展"
if [ ! -f mjvalue/mjvalue_rs.so ] || [ -n "$(find mjvalue_rs/src mjvalue_rs/Cargo.toml -newer mjvalue/mjvalue_rs.so 2>/dev/null)" ]; then
    PY=$PY bash scripts/build_rust.sh
else
    echo "已是最新：mjvalue/mjvalue_rs.so"
fi

stamp "== 3. 检查第一步 V_g 是否跑完并达标"
[ -f runs/vg_main/DONE ] && [ -f "$TEACHER" ] || { echo "V_g 还没跑完（缺 runs/vg_main/DONE 或 $TEACHER）：先完成 bash scripts/start_nohup.sh vg"; exit 1; }
if [ "${FORCE:-0}" = "1" ]; then
    echo "FORCE=1：跳过达标检查"
else
    $PY - <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open("runs/vg_main/metrics.jsonl", encoding="utf-8")]
r = min(rows, key=lambda x: x["valid"]["end_kl_v"])
v, t12 = r["valid"], r["valid"]["by_turn"]["turn12+"]
checks = [
    ("局终 KL 比 GRP 低至少 1%", v["end_kl_v"] <= 0.99 * v["end_kl_grp"], f"{v['end_kl_v']:.4f} / {v['end_kl_grp']:.4f}"),
    ("巡目 12+ 比 GRP 低", t12["end_kl_v"] < t12["end_kl_grp"], f"{t12['end_kl_v']:.4f} / {t12['end_kl_grp']:.4f}"),
    ("valid−train < 0.02", r["train_valid_gap"] < 0.02, f"{r['train_valid_gap']:+.4f}"),
    ("相邻决策点漂移 |·| < 0.005", abs(v["drift_step"]) < 0.005, f"{v['drift_step']:+.4f}"),
]
for name, ok, val in checks:
    print(f"  [{'通过' if ok else '未通过'}] {name}：{val}")
if not all(ok for _, ok, _ in checks):
    sys.exit("V_g 未达标，不训练自身视角模型。把 runs/vg_summary.md 发给仓库主人确认；确认要继续时用 FORCE=1")
print(f"V_g 达标（step {r['step']}）")
PYEOF
fi

stamp "== 4. 单元测试"
$PY -m unittest discover -s tests

stamp "== 5. 小样本跑通测试（40 步）"
rm -rf runs/_sv_check
launch configs/sv_b1.json runs/_sv_check --max-steps 40 --limit-train-games 3000 \
    --set train.eval_games=200 train.eval_every_steps=20 train.log_every=10 train.warmup_steps=10
rm -rf runs/_sv_check

run_one() {  # run_one <配置> <输出目录> <epoch>
    local cfg=$1 out=$2 ep=$3
    stamp "== 训练 $out（$cfg，$ep epoch，日志 $out.log）"
    if [ -f "$out/DONE" ]; then echo "已完成，跳过"; else
        launch "$cfg" "$out" --resume --set train.epochs="$ep" 2>&1 | tee -a "$out.log"
    fi
}

stamp "== 6. 主训练：B1 + 猜手牌"
run_one configs/sv_b1.json runs/sv_main "$MAIN_EPOCHS"
if [ "${SKIP_ABLATION:-0}" != "1" ]; then
    stamp "== 7. 对照实验（各 1 epoch，与主训练第 1 个 epoch 附近的评估比较）"
    run_one configs/sv_b1_nobelief.json runs/sv_ab_nobelief 1
    run_one configs/sv_b0.json runs/sv_ab_b0 1
fi

stamp "== 8. 汇总与打包"
$PY - <<'PYEOF' | tee runs/sv_summary.md
import glob, json, os
def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]
def row(name, r, meta):
    v, st, te = r["valid"], r["valid"]["student"], r["valid"]["teacher"]
    b = v.get("belief")
    f = lambda x: "—" if x is None else f"{x:+.4f}"
    m = meta["config"]["model"]
    belief = "—" if b is None else "%.3f/%.3f" % (b["count_acc_held"], b["tenpai_acc"])
    print(f"| {name} | {m['arch']} | {'开' if m['belief_head'] else '关'} | {r['step']} | {v['kl_v']:.4f} | {v['kl_q']:.4f} | "
          f"{v['by_turn']['turn12+']['kl_v']:.4f} | {st['end_kl_grp']:.4f}/{st['end_kl_v']:.4f}/{te['end_kl_v']:.4f} | "
          f"{v['info_mean']:+.4f}/{v['info_rms']:.4f} | {f(st['adv_dealin'])}/{f(st['adv_safe'])} | "
          f"{belief} | {r['train_valid_gap']:+.4f} |")
print("# 自身视角模型 V_h 训练汇总（valid_select）\n")
print("| 训练 | 结构 | 猜手牌 | 步数 | KL V | KL Q | 巡目12+ KL V | 局终KL GRP/V_h/V_g | 信息运气 均值/rms | A 放铳/安全 | 持有牌张数准确率/是否听牌 | valid−train |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
metas = {}
for path in sorted(glob.glob("runs/sv_*/metrics.jsonl")):
    d = os.path.dirname(path)
    rows = load(path)
    meta = json.load(open(os.path.join(d, "run_meta.json"), encoding="utf-8"))
    metas[os.path.basename(d)] = (rows, meta)
    row(os.path.basename(d), min(rows, key=lambda x: x["valid"]["select"]), meta)
if "sv_main" in metas:  # 对照实验只训了 1 epoch：主训练取最接近同样步数的评估，公平比较
    rows, meta = metas["sv_main"]
    for name, (ab_rows, _) in metas.items():
        if name.startswith("sv_ab_"):
            target = ab_rows[-1]["step"]
            row(f"sv_main@{target}", min(rows, key=lambda x: abs(x["step"] - target)), meta)
            break
PYEOF
stamp_name=$(date '+%Y%m%d_%H%M')
tar czf "sv_results_${stamp_name}.tgz" runs/sv_summary.md runs/sv_*.log runs/sv_*/metrics.jsonl runs/sv_*/run_meta.json \
    runs/sv_main/best.pt
echo "结果包：training/value/sv_results_${stamp_name}.tgz（含主训练 best.pt）"
stamp "全部完成"
