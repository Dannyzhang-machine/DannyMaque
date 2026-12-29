#!/usr/bin/env bash
# rl_v6 服务器训练脚本（Linux 双卡 3090 Ti / 4080）：
# 连续多结算向量 w-conditioned B0+FiLM+belief/dealin + 4 席异构/同构多目标自对弈 + Route 3 超压缩分叉
# 在 training/selfplay 目录执行：
#   nohup bash scripts/rl_v6_server.sh > runs/rl_v6_server.log 2>&1 &
# 可选环境变量：
#   PY（默认 python3）、HOURS（默认 24）、EVAL_SEEDS（默认 8000）、GPUS（默认 0,1）、
#   BACKEND（cpu 或 gpu，默认 cpu）、DISTILL_STEPS（默认 0）、SETS（额外 --set 覆盖项）、SKIP_CHECK=1
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-4}

PY=${PY:-python3}
HOURS=${HOURS:-24}
EVAL_SEEDS=${EVAL_SEEDS:-8000}
GPUS=${GPUS:-0,1}
BACKEND=${BACKEND:-cpu}
DISTILL_STEPS=${DISTILL_STEPS:-0}
SETS=${SETS:-}
NAME=${NAME:-rl_v6}
BASE=configs/rl_v6.json
S42=../../models/baselines/mortal_s42/s42-inference.pth
HUMAN=runs/human_replay
POL_SRC=../../models/policy/rl_it240_20261124.pt
S3_SRC=../../models/policy/saint3_it200_20261124.pt
VG_SRC=../../models/value/vg_v2_20261015.pt
POL_INIT=../../models/policy/rl_v6_init.pt
VG_INIT=../../models/value/vg_v6_init.pt
threads=$(nproc)
RUN=runs/$NAME
mkdir -p "$RUN"
stamp() { echo "[$(date '+%F %T')] $*"; }
# shellcheck source=scripts/diag.sh
source scripts/diag.sh

stamp "== 1. 环境、前提、Rust 扩展与 warm-start（$BASE → $RUN，backend=$BACKEND）"
pgrep -af "mjselfplay.train_rl|mjselfplay.paired|mjselfplay.qdata|mjselfplay.qmodel|mjeval" \
    && { echo "已经有训练或评估在跑，先停掉（上面是进程）"; exit 1; }
$PY -c "import torch; n = torch.cuda.device_count(); print('torch', torch.__version__, 'GPU 数', n); assert n >= 2, '需要两张卡'"
for f in "$POL_SRC" "$VG_SRC" ../../models/grp/grp_v1_20261013.pt \
         ../../models/baselines/mortal_community/mortal_582500.pth "$S42" \
         ../../software/Model/checkpoint/model_bestpoint_danny.pth; do
    [ -f "$f" ] || { echo "缺少 $f"; exit 1; }
done
nshard=$(find "$HUMAN" -maxdepth 1 -name 'shard_*.pt' 2>/dev/null | wc -l)
[ "$nshard" -ge 8 ] || { echo "$HUMAN 里只有 $nshard 个分片，至少要前 8 个"; exit 1; }

if ! command -v cargo >/dev/null 2>&1; then
    if [ -x "$HOME/.cargo/bin/cargo" ]; then
        export PATH="$HOME/.cargo/bin:$PATH"
    elif [ -x ../../.cargo/bin/cargo ]; then
        export PATH="$(realpath ../../.cargo/bin):$PATH" CARGO_HOME="$(realpath ../../.cargo)"
        [ -d ../../.rustup ] && export RUSTUP_HOME="$(realpath ../../.rustup)"
    fi
fi

# 检查 libriichi 是否已有 Patch 6（KyokuSim.prepare_prefixes / run_truncated）
if ! $PY -c "import sys; sys.path.insert(0, '.'); from mjselfplay import load_libriichi; sim = load_libriichi().arena.KyokuSim(); assert hasattr(sim, 'prepare_prefixes') and hasattr(sim, 'run_truncated')" 2>/dev/null; then
    stamp "编译 libriichi（Patch 6：PrefixCache + encode_priv_51 + run_truncated）"
    PY=$PY bash scripts/build_libriichi.sh
fi
if [ ! -f ../value/mjvalue/mjvalue_rs.so ]; then
    stamp "编译 mjvalue_rs"
    (cd ../value && PY=$PY bash scripts/build_rust.sh)
fi
if [ "$BACKEND" = "gpu" ]; then
    stamp "检查/编译 GPU rollout cubin（auto-arch）"
    CUDA_VISIBLE_DEVICES=$GPUS $PY ../experiments/gpu_rollout/build_device.py --arch auto || stamp "GPU cubin 编译失败，将自动回退 CPU"
fi

if [ ! -f "$POL_INIT" ] || [ ! -f "$VG_INIT" ]; then
    stamp "生成 rl_v6 初始权重（POL=$POL_INIT，VG=$VG_INIT，distill_steps=$DISTILL_STEPS）"
    distill_args=()
    if [ "$DISTILL_STEPS" -gt 0 ]; then
        distill_args=(--distill-steps "$DISTILL_STEPS" --human-dir "$HUMAN")
        [ -f "$S3_SRC" ] && distill_args+=(--saint3-src "$S3_SRC")
    fi
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PY scripts/warmstart_v6.py \
        --policy-src "$POL_SRC" --policy-out "$POL_INIT" \
        --vg-src "$VG_SRC" --vg-out "$VG_INIT" "${distill_args[@]}"
fi

diag_init "$RUN/diag"
cat "$RUN/diag/env.txt"

if [ "${SKIP_CHECK:-0}" != 1 ] && [ ! -f "$RUN/last.pt" ]; then
    stamp "== 2. 开训前检查：单元测试 + 真实配置 2 次完整迭代"
    $PY -m pytest tests/test_rl_v6.py -q
    rm -rf "runs/_${NAME}_check"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads \
        $PY -m mjselfplay.train_rl --config "$BASE" --out-dir "runs/_${NAME}_check" --max-iters 2 \
        --set rollout.encode_threads=$threads critic.device=cuda:1 branch.backend=$BACKEND $SETS
    CHECK="runs/_${NAME}_check" $PY - <<'PYEOF'
import json, math, os
d = os.environ["CHECK"]
rec = [json.loads(l) for l in open(f"{d}/metrics.jsonl", encoding="utf-8")][-1]
meta = json.load(open(f"{d}/run_meta.json", encoding="utf-8"))
b = rec["branch"]
print("检查：对局", rec["games"], "样本", rec["samples"], "用时", round(rec["sec_total"]), "s",
      "CUDA Graph", meta.get("cuda_graph"), "分叉局面", b.get("positions"), "叶子", b.get("leaf_count"),
      "漂移 bias", b.get("leaf_full_bias"), "corr", b.get("leaf_full_corr"))
assert meta.get("cuda_graph"), "CUDA Graph 没有打开"
assert b.get("positions", 0) > 0 and b["errors"] <= 0.05 * max(1, b["jobs"]), "分叉推演失败"
assert math.isfinite(rec["kl_ref"]) and math.isfinite(rec["policy_loss"]), "PPO 指标非有限"
PYEOF
    rm -rf "runs/_${NAME}_check"
fi

if [ ! -f "$RUN/deadline.txt" ]; then
    echo $(( $(date +%s) + ${HOURS%.*} * 3600 )) > "$RUN/deadline.txt"
fi
END=$(cat "$RUN/deadline.txt")
stamp "== 3. 训练到 $(date -d "@$END" '+%F %T')（$threads CPU 线程；内存保护退出或崩溃后自动续训）"
cp "$BASE" "$RUN/config.json"
n=0
crashes=0
while [ "$(date +%s)" -lt "$END" ] && [ ! -f "$RUN/DONE" ]; do
    n=$((n + 1))
    rc=0
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads diag_run "train_$n" "$RUN.log" \
        $PY -m mjselfplay.train_rl --config "$RUN/config.json" --out-dir "$RUN" --resume --deadline "$END" \
        --set rollout.encode_threads=$threads critic.device=cuda:1 branch.backend=$BACKEND $SETS || rc=$?
    if [ "$rc" -eq 0 ]; then
        break
    elif [ "$rc" -eq 75 ]; then
        stamp "第 $n 段：内存保护退出（可用内存不足），从断点续训"
    else
        crashes=$((crashes + 1))
        stamp "第 $n 段：训练出错（退出码 $rc，第 $crashes 次）"
        tail -2000 "$RUN.log" | grep -vE '^ +[0-9]+: |^ +at ' | tail -40
        if [ "$crashes" -ge 3 ]; then
            stamp "连续出错 3 次，停止训练"
            break
        fi
        sleep 30
    fi
done

it=$($PY -c "import torch; print(torch.load('$RUN/last.pt', map_location='cpu', weights_only=False)['iteration'])")
cp "$RUN/ema_last.pt" "$RUN/${NAME}_ema_final.pt"
stamp "训练结束：到第 $it 次迭代（共 $n 段，出错 $crashes 次）"
grep "^it \|推演 \|梯度噪声\|分项" "$RUN.log" | tail -12 || true

stamp "== 4. 资源汇总"
cat "$RUN"/diag/res_train_*.jsonl > "$RUN/diag/res_train_all.jsonl" 2>/dev/null || true
$PY -m mjselfplay.resmon summary --metrics "$RUN/metrics.jsonl" --res "$RUN/diag/res_train_all.jsonl" \
    --threads "$RUN/trace/threads.json" --out "$RUN/diag/resource_summary.md" > /dev/null || true

stamp "== 5. 打包"
pkg="${NAME}_$(date '+%Y%m%d_%H%M').tgz"
gzip -kf "$RUN/diag/res_train_all.jsonl" 2>/dev/null || true
files=()
shopt -s nullglob
for f in "$RUN.log" "$RUN/metrics.jsonl" "$RUN/run_meta.json" "$RUN/config.json" \
         "$RUN/${NAME}_ema_final.pt" "$RUN/trace" "$RUN/diag/env.txt" "$RUN/diag/resource_summary.md" \
         "$RUN/diag/res_train_all.jsonl.gz" "$RUN"/diag/crash_* "$RUN"/snapshots/it*[05]0_ema.pt; do
    [ -e "$f" ] && files+=("$f")
done
shopt -u nullglob
tar czf "$pkg" "${files[@]}"
echo "结果包：training/selfplay/$pkg（$(du -h "$pkg" | cut -f1)）"
stamp "全部完成"
