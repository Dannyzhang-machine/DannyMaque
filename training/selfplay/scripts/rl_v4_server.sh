#!/usr/bin/env bash
# rl_v4（3090 Ti）：从 rl_v1 接着练 HOURS 小时（默认 18），然后与 rl_v1 在同一组牌山上配对评估（duplicate 1v3 对留出的 S42）。
# 在 training/selfplay 目录执行：
#   nohup bash scripts/rl_v4_server.sh > runs/rl_v4_server.log 2>&1 &
# 做法见 training/selfplay/README.md「第四轮 rl_v4」：GAE 覆盖全部局面 + 有争议局面的分叉推演（两者取平均）、
# 有效批 8192 的梯度累积（同时记录梯度噪声尺度）、权重 EMA 0.99 作为交付。
# 截止时刻第一次运行时写进 runs/rl_v4/deadline.txt；内存保护退出（退出码 75）或崩溃后自动续训，直到截止时刻。
# 中途整个脚本被打断（重启机器等）时重跑同一条命令：沿用原截止时刻接着练；已过截止时刻就直接做评估。
# 环境变量：PY、HOURS（默认 18）、EVAL_SEEDS（默认 8000，局数 = 4 倍）、GPUS（默认 0,1）、SETS（额外的 --set 覆盖项）、
#           SKIP_CHECK=1（跳过开训前的单元测试与 1 次迭代的真实模型检查）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
# 对局、推演、打分都开线程，glibc 默认每个线程一块堆，释放的大数组留在各自堆里
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-4}
PY=${PY:-python3}
HOURS=${HOURS:-18}
EVAL_SEEDS=${EVAL_SEEDS:-8000}
GPUS=${GPUS:-0,1}
SETS=${SETS:-}
NAME=rl_v4
BASE=configs/rl_v4.json
S42=../../models/baselines/mortal_s42/s42-inference.pth
threads=$(nproc)
RUN=runs/$NAME
mkdir -p "$RUN"
stamp() { echo "[$(date '+%F %T')] $*"; }
# shellcheck source=scripts/diag.sh
source scripts/diag.sh

stamp "== 1. 环境与前提（$BASE → $RUN）"
pgrep -af "mjselfplay.train_rl|mjselfplay.paired|mjselfplay.qdata|mjeval" && { echo "已经有训练或评估在跑，先停掉（上面是进程）"; exit 1; }
$PY -c "import torch; n = torch.cuda.device_count(); print('torch', torch.__version__, 'GPU 数', n); assert n >= 2, '需要两张卡'"
[ -f ../value/mjvalue/mjvalue_rs.so ] || { echo "缺少 mjvalue_rs.so：先在 training/value 运行 bash scripts/build_rust.sh"; exit 1; }
ls mjselfplay/libriichi*.so >/dev/null 2>&1 || { stamp "编译 libriichi"; bash scripts/build_libriichi.sh; }
$PY -c "import sys; sys.path.insert(0, '.'); from mjselfplay import load_libriichi; assert hasattr(load_libriichi().arena, 'KyokuSim'), 'libriichi 缺 KyokuSim：bash scripts/build_libriichi.sh'"
for f in ../../models/policy/rl_v1_20261019.pt ../../models/policy/pi0_bc_20261016.pt ../../models/value/vg_v2_20261015.pt \
         ../../models/value/vh_v2_20261016.pt ../../models/grp/grp_v1_20261013.pt \
         ../../models/baselines/mortal_community/mortal_582500.pth "$S42" \
         ../../software/Model/checkpoint/model_bestpoint_danny.pth; do
    [ -f "$f" ] || { echo "缺少 $f"; exit 1; }
done
[ -f runs/human_replay/meta.json ] || { echo "缺少人类轨迹缓存 runs/human_replay（rl_gae / rl_v2 时编码过）"; exit 1; }
diag_init "$RUN/diag"
cat "$RUN/diag/env.txt"

if [ "${SKIP_CHECK:-0}" != 1 ] && [ ! -f "$RUN/last.pt" ]; then
    stamp "== 2. 开训前检查：单元测试（约 5 分钟）+ 真实模型 1 次迭代（约 5 分钟）"
    $PY -m unittest tests.test_selfplay.BranchTest tests.test_selfplay.PPOTest tests.test_selfplay.AccumTest \
        tests.test_selfplay.TraceTest tests.test_selfplay.ResmonTest tests.test_selfplay.AdvantageTest
    rm -rf runs/_rl_v4_check
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads \
        $PY -m mjselfplay.train_rl --config "$BASE" --out-dir runs/_rl_v4_check --max-iters 1 \
        --set rollout.seeds_per_iter=8 rollout.encode_threads=$threads critic.device=cuda:1 \
        branch.budget_jobs=3000 branch.max_seconds=60 $SETS
    $PY - <<'PYEOF'
import json
rec = [json.loads(l) for l in open("runs/_rl_v4_check/metrics.jsonl", encoding="utf-8")][-1]
b, g = rec["branch"], rec["grad_noise"]
print("检查：推演", b.get("positions"), "个局面，失败", b.get("errors"), "；PPO 项占", round(b["pg_frac"], 3),
      "；梯度噪声尺度", g.get("b_simple"), "（", g.get("steps"), "次更新）")
assert b.get("positions", 0) > 0 and b["errors"] <= 0.05 * max(1, b["jobs"]), "推演没有跑起来或失败太多"
assert b["pg_frac"] > 0.9, "gae_on_uncertain 没有生效（不确定的局面没有 PPO 项）"
assert g.get("steps", 0) >= 1, "梯度累积 / 噪声尺度没有记录"
PYEOF
    ls runs/_rl_v4_check/trace/
    rm -rf runs/_rl_v4_check
fi

# 截止时刻：第一次运行时定下，之后重跑沿用
if [ ! -f "$RUN/deadline.txt" ]; then
    echo $(( $(date +%s) + ${HOURS%.*} * 3600 )) > "$RUN/deadline.txt"
fi
END=$(cat "$RUN/deadline.txt")
stamp "== 3. 训练到 $(date -d "@$END" '+%F %T')（$threads 个 CPU 线程；内存保护退出或崩溃后自动续训）"
cp "$BASE" "$RUN/config.json"
n=0
crashes=0
while [ "$(date +%s)" -lt "$END" ] && [ ! -f "$RUN/DONE" ]; do
    n=$((n + 1))
    rc=0
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads diag_run "train_$n" "$RUN.log" \
        $PY -m mjselfplay.train_rl --config "$RUN/config.json" --out-dir "$RUN" --resume --deadline "$END" \
        --set rollout.encode_threads=$threads critic.device=cuda:1 $SETS || rc=$?
    if [ "$rc" -eq 0 ]; then
        break
    elif [ "$rc" -eq 75 ]; then
        stamp "第 $n 段：内存保护退出（可用内存不足），从断点续训"
    else
        crashes=$((crashes + 1))
        stamp "第 $n 段：训练出错（退出码 $rc，第 $crashes 次），日志最后 40 行："
        tail -40 "$RUN.log"
        if [ "$crashes" -ge 3 ]; then
            stamp "连续出错 3 次，停止训练（诊断在 $RUN/diag/）；仍然评估已有的 EMA"
            break
        fi
        sleep 30
    fi
done
it=$($PY -c "import torch; print(torch.load('$RUN/last.pt', map_location='cpu', weights_only=False)['iteration'])")
cp "$RUN/ema_last.pt" "$RUN/rl_v4_ema_final.pt"
stamp "训练结束：到第 $it 次迭代（共 $n 段，出错 $crashes 次）"
grep "^it \|推演 \|梯度噪声" "$RUN.log" | tail -9 || true

stamp "== 4. 资源与阶段汇总"
cat "$RUN"/diag/res_train_*.jsonl > "$RUN/diag/res_train_all.jsonl" 2>/dev/null || true
$PY -m mjselfplay.resmon summary --metrics "$RUN/metrics.jsonl" --res "$RUN/diag/res_train_all.jsonl" \
    --threads "$RUN/trace/threads.json" --out "$RUN/diag/resource_summary.md" > /dev/null || echo "资源汇总失败（不影响结果）"
head -30 "$RUN/diag/resource_summary.md" || true

stamp "== 5. 配对评估：rl_v1 与 rl_v4（EMA）各 $((4 * EVAL_SEEDS)) 局，duplicate 1v3 对留出的 S42"
CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads diag_run eval "$RUN.eval.log" \
    $PY -m mjselfplay.paired --champion "mortal:$S42" \
    --challenger rl_v1=policy:../../models/policy/rl_v1_20261019.pt \
    --challenger rl_v4=policy:"$RUN/rl_v4_ema_final.pt" \
    --baseline rl_v1 --seeds "$EVAL_SEEDS" --out "$RUN/eval_s42" --devices cuda:0,cuda:1 --threads-per-device 2 \
    || stamp "评估出错（退出码 $?），日志 $RUN.eval.log；照常打包"
cat "$RUN/eval_s42/summary.md" 2>/dev/null || true

stamp "== 6. 打包"
name="rl_v4_$(date '+%Y%m%d_%H%M').tgz"
gzip -kf "$RUN/diag/res_train_all.jsonl" 2>/dev/null || true
# 每 100 次迭代的 EMA 快照一起带回（之后在 4080 上做面板，看进步发生在哪一段）
files=()
shopt -s nullglob
for f in "$RUN.log" "$RUN.eval.log" "$RUN/metrics.jsonl" "$RUN/run_meta.json" "$RUN/config.json" "$RUN/eval_s42" \
         "$RUN/rl_v4_ema_final.pt" "$RUN/trace" "$RUN/diag/env.txt" "$RUN/diag/resource_summary.md" \
         "$RUN/diag/res_train_all.jsonl.gz" "$RUN"/diag/crash_* "$RUN"/snapshots/it*00_ema.pt; do
    [ -e "$f" ] && files+=("$f")
done
shopt -u nullglob
tar czf "$name" "${files[@]}"
echo "结果包：training/selfplay/$name（$(du -h "$name" | cut -f1)）"
stamp "全部完成"
