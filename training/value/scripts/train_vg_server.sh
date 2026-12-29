#!/usr/bin/env bash
# v2 全局场况模型 V_g 服务器全流程。在 training/value 目录执行；推荐后台启动：
#   bash scripts/start_nohup.sh vg         # 后台运行，日志在 runs/train_vg_server.log
#   bash scripts/train_vg_server.sh        # 前台运行（调试用）
# 步骤：环境检查 → 构建 Rust 扩展 → 生成 labels_v2（缺则生成，不重扫原始牌谱）→ 单元测试
#       → 小样本跑通测试 → λ 扫描（0.5 / 0.8 / 0.95，各 1 epoch）→ 按 valid 局终 KL 选 λ → 主训练（6 epoch）→ 汇总打包
# 前提：data/ 里已有 v1 的预处理结果（games_*.bin、labels_v1.npz、value_v1.manifest.json）；没有时先跑一次
#       python -m mjvalue.preprocess --grp-model "$GRP_MODEL" --out data
# 任一步失败立即退出。重复执行会跳过已完成的步骤，未完成的训练从 last.pt 续训。
# 环境变量：NPROC（卡数，默认全部 GPU）、PY、GRP_MODEL（默认 ../../models/grp/grp_v1_20261013.pt）、
#          LAMBDAS（默认 "0.5 0.8 0.95"）、MAIN_EPOCHS（默认 6）、SKIP_SWEEP=1 且 LAMBDA=<值> 时直接主训练
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
NGPU=$(n=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU"); echo $(( n > 0 ? n : 1 )))
NPROC=${NPROC:-$NGPU}
GRP_MODEL=${GRP_MODEL:-../../models/grp/grp_v1_20261013.pt}
LAMBDAS=${LAMBDAS:-"0.5 0.8 0.95"}
MAIN_EPOCHS=${MAIN_EPOCHS:-6}
mkdir -p runs
stamp() { echo "[$(date '+%F %T')] $*"; }

launch() {  # launch <输出目录> [额外参数...]
    local out=$1; shift
    if [ "$NPROC" -gt 1 ]; then
        torchrun --standalone --nproc_per_node="$NPROC" -m mjvalue.train_vg --config configs/vg_b1.json --out-dir "$out" "$@"
    else
        $PY -m mjvalue.train_vg --config configs/vg_b1.json --out-dir "$out" "$@"
    fi
}

stamp "== 1. 环境检查"
$PY - <<'PYEOF'
import shutil, torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "GPU 数", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(" ", i, torch.cuda.get_device_name(i), "bf16", torch.cuda.is_bf16_supported())
assert torch.cuda.is_available(), "没有可用 GPU"
print("磁盘可用", shutil.disk_usage(".").free // 2**30, "GB（labels_v2.npz 约 0.6 GB）")
PYEOF

stamp "== 2. 构建 Rust 扩展（v2 新增轨迹模式与特权观测，必须重新构建）"
if [ ! -f mjvalue/mjvalue_rs.so ] || [ -n "$(find mjvalue_rs/src mjvalue_rs/Cargo.toml -newer mjvalue/mjvalue_rs.so 2>/dev/null)" ]; then
    PY=$PY bash scripts/build_rust.sh
else
    echo "已是最新：mjvalue/mjvalue_rs.so"
fi

stamp "== 3. GRP 标签 labels_v2"
[ -f data/value_v1.manifest.json ] || { echo "data/ 里没有预处理结果：先运行 $PY -m mjvalue.preprocess --grp-model $GRP_MODEL --out data"; exit 1; }
[ -f "$GRP_MODEL" ] || { echo "缺少 GRP 模型 $GRP_MODEL"; exit 1; }
need=$($PY - "$GRP_MODEL" <<'PYEOF'
import hashlib, json, os, sys
m = json.load(open("data/value_v1.manifest.json", encoding="utf-8"))
sha = hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest()
if m["labels"]["grp_model_sha256"] != sha:
    sys.exit("data/ 的 Φ 标签不是由当前 GRP 模型生成的：确认 GRP_MODEL 是否正确")
v2 = m.get("labels_v2")
print("yes" if v2 is None or v2["grp_model_sha256"] != sha or not os.path.exists("data/labels_v2.npz") else "no")
PYEOF
)
if [ "$need" = "yes" ]; then
    $PY -m mjvalue.preprocess --grp-model "$GRP_MODEL" --out data --labels-only
else
    echo "labels_v2.npz 已存在且与 GRP 一致"
fi

stamp "== 4. 单元测试"
$PY -m unittest discover -s tests

stamp "== 5. 小样本跑通测试（40 步）"
rm -rf runs/_vg_check
launch runs/_vg_check --max-steps 40 --limit-train-games 3000 \
    --set train.eval_games=200 train.eval_every_steps=20 train.log_every=10 train.warmup_steps=10
rm -rf runs/_vg_check

best_lambda() {  # 各 λ 扫描结果里 valid 局终 KL 最低的那个
    $PY - $LAMBDAS <<'PYEOF'
import json, sys
best = None
for lam in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"runs/vg_lam{lam}/metrics.jsonl", encoding="utf-8")]
    kl = min(r["valid"]["end_kl_v"] for r in rows)
    print(f"λ={lam}: 最佳 valid 局终 KL {kl:.5f}", file=sys.stderr)
    if best is None or kl < best[1] - 2e-4:  # 差距 < 2e-4 时保留先列出的（默认 0.5 → 0.8 → 0.95）
        best = (lam, kl)
print(best[0])
PYEOF
}

if [ "${SKIP_SWEEP:-0}" != "1" ]; then
    for lam in $LAMBDAS; do
        stamp "== 6. λ 扫描：λ=$lam，1 epoch（日志 runs/vg_lam$lam.log）"
        if [ -f "runs/vg_lam$lam/DONE" ]; then echo "已完成，跳过"; else
            launch "runs/vg_lam$lam" --resume --set train.lam="$lam" train.epochs=1 2>&1 | tee -a "runs/vg_lam$lam.log"
        fi
    done
    LAMBDA=$(best_lambda)
fi
LAMBDA=${LAMBDA:?SKIP_SWEEP=1 时需要用 LAMBDA=<值> 指定 λ}
echo "选定 λ=$LAMBDA" | tee runs/VG_LAMBDA

stamp "== 7. 主训练：λ=$LAMBDA，$MAIN_EPOCHS epoch（日志 runs/vg_main.log）"
if [ -f runs/vg_main/DONE ]; then echo "已完成，跳过"; else
    launch runs/vg_main --resume --set train.lam="$LAMBDA" train.epochs="$MAIN_EPOCHS" 2>&1 | tee -a runs/vg_main.log
fi

stamp "== 8. 汇总与打包"
$PY - <<'PYEOF' | tee runs/vg_summary.md
import glob, json, os
print("# 全局场况模型 V_g 训练汇总（valid_select）\n")
print("| 训练 | λ | 步数 | 局终KL V | 局终KL GRP | 巡目12+ V/GRP | 终局NLL V/GRP | 漂移 步/局终 | valid−train | A 放铳/安全 |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for path in sorted(glob.glob("runs/vg_*/metrics.jsonl")):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    r = min(rows, key=lambda x: x["valid"]["end_kl_v"])
    v = r["valid"]
    meta = json.load(open(os.path.join(os.path.dirname(path), "run_meta.json"), encoding="utf-8"))
    t12 = v["by_turn"]["turn12+"]
    f = lambda x: "—" if x is None else f"{x:+.4f}"
    print(f"| {os.path.basename(os.path.dirname(path))} | {meta['resolved_train']['lam']} | {r['step']} | {v['end_kl_v']:.4f} | "
          f"{v['end_kl_grp']:.4f} | {t12['end_kl_v']:.4f}/{t12['end_kl_grp']:.4f} | {v['final_nll_v']:.4f}/{v['final_nll_grp']:.4f} | "
          f"{v['drift_step']:+.4f}/{v['drift_end']:+.4f} | {r['train_valid_gap']:+.4f} | {f(v['adv_dealin'])}/{f(v['adv_safe'])} |")
PYEOF
stamp_name=$(date '+%Y%m%d_%H%M')
tar czf "vg_results_${stamp_name}.tgz" runs/vg_summary.md runs/VG_LAMBDA runs/vg_*.log \
    runs/vg_*/metrics.jsonl runs/vg_*/run_meta.json runs/vg_main/best.pt
echo "结果包：training/value/vg_results_${stamp_name}.tgz（约 60 MB，含主训练 best.pt）"
stamp "全部完成"
