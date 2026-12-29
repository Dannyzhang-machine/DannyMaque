#!/usr/bin/env bash
# rl_v3 的一段：训练 HOURS 小时（从上一段的断点接着练），然后与 rl_v1 在同一组牌山上配对评估。在 training/selfplay 目录执行：
#   nohup bash scripts/rl_v3_server.sh > runs/rl_v3_server.log 2>&1 &
# 第一段从 rl_v1 出发；之后每次运行同一条命令就是下一段（自动 --resume）。每段结束打一个结果包。
# 做法见 training/selfplay/README.md「rl_v3」：有争议的局面用分叉推演给出全部候选的优势，其余局面照旧 GAE。
# 环境变量：PY、HOURS（这一段训练几小时，默认 3）、EVAL_SEEDS（评估种子数，局数 = 4 倍，默认 8000）、
#           GPUS（默认 0,1）、NAME（默认 rl_v3）、SETS（额外的 --set 覆盖项，空格分隔）、SKIP_CHECK=1（跳过测试与跑通）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
# 对局、推演、打分都开线程，glibc 默认每个线程一块堆，释放的大数组留在各自堆里，常驻内存只涨不跌
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-4}
PY=${PY:-python3}
HOURS=${HOURS:-3}
EVAL_SEEDS=${EVAL_SEEDS:-8000}
GPUS=${GPUS:-0,1}
NAME=${NAME:-rl_v3}
SETS=${SETS:-}
BASE=configs/rl_v3.json
threads=$(nproc)
RUN=runs/$NAME
mkdir -p "$RUN"
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "== 1. 环境与前提（$BASE → $RUN，这一段训练 $HOURS 小时）"
pgrep -af "mjselfplay.train_rl|mjselfplay.paired|mjeval" && { echo "已经有训练或评估在跑，先停掉（上面是进程）"; exit 1; }
$PY -c "import torch; n = torch.cuda.device_count(); print('torch', torch.__version__, 'GPU 数', n); assert n >= 2, '需要两张卡'"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || true
free -g || true
[ -f ../value/mjvalue/mjvalue_rs.so ] || { echo "缺少 mjvalue_rs.so：先在 training/value 运行 bash scripts/build_rust.sh"; exit 1; }
ls mjselfplay/libriichi*.so >/dev/null 2>&1 || { stamp "编译 libriichi"; bash scripts/build_libriichi.sh; }
$PY -c "import sys; sys.path.insert(0, '.'); from mjselfplay import load_libriichi; assert hasattr(load_libriichi().arena, 'KyokuSim'), 'libriichi 缺 KyokuSim：bash scripts/build_libriichi.sh'"
for f in ../../models/policy/rl_v1_20261019.pt ../../models/policy/pi0_bc_20261016.pt ../../models/value/vg_v2_20261015.pt \
         ../../models/value/vh_v2_20261016.pt ../../models/grp/grp_v1_20261013.pt \
         ../../models/baselines/mortal_community/mortal_582500.pth ../../models/baselines/mortal_s42/s42-inference.pth \
         ../../software/Model/checkpoint/model_bestpoint_danny.pth; do
    [ -f "$f" ] || { echo "缺少 $f"; exit 1; }
done
[ -f runs/human_replay/meta.json ] || { echo "缺少人类轨迹缓存 runs/human_replay（rl_gae / rl_v2 时编码过；没有的话先跑 scripts/rl_server.sh 的第 1b 步）"; exit 1; }
echo "人类轨迹分片：$(ls runs/human_replay/shard_*.pt | wc -l) 个"
df -h runs | tail -1

if [ "${SKIP_CHECK:-0}" != 1 ] && [ ! -f "$RUN/last.pt" ]; then
    stamp "== 2. 单元测试（含很小的随机模型端到端，带推演，约 5 分钟）"
    $PY -m unittest tests.test_selfplay.BranchTest tests.test_selfplay.PPOTest tests.test_selfplay.AdvantageTest tests.test_selfplay.EndToEndTest
    stamp "== 3. 真实模型小样本跑通（2 次迭代、很少的对局与推演）"
    rm -rf runs/_rl_v3_check
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads \
        $PY -m mjselfplay.train_rl --config "$BASE" --out-dir runs/_rl_v3_check --max-iters 2 \
        --set rollout.seeds_per_iter=8 rollout.encode_threads=$threads critic.device=cuda:1 \
        branch.budget_jobs=3000 branch.max_seconds=60 $SETS
    $PY - <<'PYEOF'
import json
rec = [json.loads(l) for l in open("runs/_rl_v3_check/metrics.jsonl", encoding="utf-8")]
b = rec[-1]["branch"]
print("跑通：推演", b.get("positions"), "个局面，", b.get("jobs"), "次，失败", b.get("errors"))
assert b.get("positions", 0) > 0 and b["errors"] <= 0.05 * max(1, b["jobs"]), "推演没有跑起来或失败太多"
PYEOF
    rm -rf runs/_rl_v3_check
fi

# 已有几段：用通配符数组计数（第一段时一个文件都没有，ls 会返回非零，在 pipefail 下让整个脚本退出）
shopt -s nullglob
segs=("$RUN"/segments/seg*_ema.pt)
shopt -u nullglob
seg=$(( ${#segs[@]} + 1 ))
stamp "== 4. 第 $seg 段训练：$HOURS 小时（$threads 个 CPU 线程）"
cp "$BASE" "$RUN/config.json"
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads \
    $PY -m mjselfplay.train_rl --config "$RUN/config.json" --out-dir "$RUN" --resume --hours "$HOURS" \
    --set rollout.encode_threads=$threads critic.device=cuda:1 $SETS >> "$RUN.log" 2>&1 \
    || { stamp "训练出错，日志最后 50 行（贴到 issue 里）："; tail -50 "$RUN.log"; exit 1; }
it=$($PY -c "import torch; print(torch.load('$RUN/last.pt', map_location='cpu', weights_only=False)['iteration'])")
mkdir -p "$RUN/segments"
cp "$RUN/ema_last.pt" "$RUN/segments/seg${seg}_ema.pt"
stamp "第 $seg 段训练结束：到第 $it 次迭代；日志 $RUN.log"
grep "^it \|推演 " "$RUN.log" | tail -6 || true

stamp "== 5. 配对评估：rl_v1 与第 $seg 段的权重平均（EMA）各 $((4 * EVAL_SEEDS)) 局，duplicate 1v3 对 Mortal 582500"
CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads \
    $PY -m mjselfplay.paired --champion mortal:../../models/baselines/mortal_community/mortal_582500.pth \
    --challenger rl_v1=policy:../../models/policy/rl_v1_20261019.pt \
    $(for ((k = 1; k <= seg; k++)); do echo "--challenger seg${k}=policy:$RUN/segments/seg${k}_ema.pt"; done) \
    --baseline rl_v1 --seeds "$EVAL_SEEDS" --out "$RUN/eval" --devices cuda:0,cuda:1 --threads-per-device 2

stamp "== 6. 打包"
name="rl_v3_seg${seg}_$(date '+%Y%m%d_%H%M').tgz"
tar czf "$name" "$RUN.log" "$RUN/metrics.jsonl" "$RUN/run_meta.json" "$RUN/config.json" "$RUN/eval" "$RUN/segments/seg${seg}_ema.pt"
echo "结果包：training/selfplay/$name（$(du -h "$name" | cut -f1)）"
stamp "这一段全部完成"
