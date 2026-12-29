#!/usr/bin/env bash
# 单个节点上的自对弈强化学习：一个实验独占本节点全部 CPU（对局与编码是瓶颈）。在 training/selfplay 目录执行：
#   nohup bash scripts/rl_server.sh > runs/rl_server.log 2>&1 &                                   # 主模型 rl_gae（续训）
#   BASE=configs/rl_v2.json NAME=rl_v2 nohup bash scripts/rl_server.sh > runs/rl_v2_server.log 2>&1 &  # 第二轮 rl_v2
# 实验 rl_gae：从 π₀ = bc 出发（bc 同时是 KL 参照和对手池里的 π₀）。
#   优势 GAE(λ=0.8)，局内 δ 用全局场况模型 V_g，每局最后一手用局末真实结果（GRP Φ；最后一局为真实名次）。
# GPU：第一张卡是学习者；第二张卡做场况模型的在线重训（V_g 的 TD(λ)，再让 V_h 回归 V_g），后台线程与下一次对局并行。
#   两张卡都跑对局线程；打分时 V_g / V_h 在第二张卡上算，PPO 每个小批两张卡各算一半（与一张卡算整批等价）。
# 在线重训混入人类轨迹：第一次运行时从 training/value/data 编码一份到 runs/human_replay（只做一次）。
#   每场取一条轨迹，约 16 个样本、每个样本约 74 KB：10 万场约 120 GB 磁盘。
#   没有 training/value/data 的机器，可以从另一台拷 runs/human_replay/meta.json 和一部分 shard_*.pt（每个约 2.4 GB）。
# 环境变量：PY、PI0（默认 models/policy 里定版的 bc）、ITERS（迭代次数上限，默认按配置）、
#           GPUS（默认 0,1）、HUMAN_GAMES（默认 100000）、BASE（基础配置，默认 configs/rl_default.json）、
#           NAME（默认 rl_gae）、SETS（额外的 --set 覆盖项，空格分隔）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
# 对局与打分每次迭代都新开线程，glibc 默认每个线程一块堆（最多 8×核数块），释放的大数组留在各自堆里，常驻内存只涨不跌
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-4}
PY=${PY:-python3}
PI0=${PI0:-../../models/policy/pi0_bc_20261016.pt}
BASE=${BASE:-configs/rl_default.json}
GPUS=${GPUS:-0,1}
HUMAN_GAMES=${HUMAN_GAMES:-100000}
NAME=${NAME:-rl_gae}
SETS=${SETS:-}
threads=$(nproc)
mkdir -p runs
stamp() { echo "[$(date '+%F %T')] $*"; }

stamp "== 1. 环境与前提（$BASE → runs/$NAME）"
$PY -c "import torch; n = torch.cuda.device_count(); print('torch', torch.__version__, 'GPU 数', n); assert n >= 2, '需要两张卡'"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
[ -f ../value/mjvalue/mjvalue_rs.so ] || { echo "缺少 mjvalue_rs.so：先在 training/value 运行 bash scripts/build_rust.sh"; exit 1; }
ls mjselfplay/libriichi*.so >/dev/null 2>&1 || { stamp "编译 libriichi"; bash scripts/build_libriichi.sh; }
[ -f "$PI0" ] || { echo "缺少初始策略 $PI0（PI0=...）"; exit 1; }
[ -f "$BASE" ] || { echo "缺少基础配置 $BASE"; exit 1; }
for f in ../../models/value/vg_v2_20261015.pt ../../models/value/vh_v2_20261016.pt ../../models/grp/grp_v1_20261013.pt; do
    [ -f "$f" ] || { echo "缺少 $f"; exit 1; }
done
# 对手权重：按配置里的对手池逐个检查（外部权重的来源见 models/baselines/README.md）
$PY - "$BASE" <<'PYEOF'
import json, sys
from pathlib import Path
c = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
missing = [o["path"] for o in c["league"]["opponents"] if o["name"] != "pi0" and not Path(o["path"]).exists()]
if missing:
    sys.exit("缺少对手权重（见 models/baselines/README.md）：\n  " + "\n  ".join(missing))
PYEOF

if [ ! -f runs/human_replay/meta.json ]; then
    for f in ../value/data/labels_v2.npz ../grp/data/grp_v1.npz; do
        [ -f "$f" ] || { echo "缺少 $f：人类轨迹缓存要从它编码；或者从另一台服务器拷 runs/human_replay（meta.json 和若干 shard_*.pt）"; exit 1; }
    done
    stamp "== 1b. 人类轨迹缓存（只做一次）：$HUMAN_GAMES 场"
    df -h runs
    CUDA_VISIBLE_DEVICES=${GPUS%%,*} $PY -m mjselfplay.human_replay build --out runs/human_replay --games "$HUMAN_GAMES"
fi
cat runs/human_replay/meta.json
echo "人类轨迹分片：$(ls runs/human_replay/shard_*.pt | wc -l) 个"

# 配置：基础配置 BASE，π₀ 的路径换成 PI0
make_config() {  # $1 = 输出路径
    $PY - "$PI0" "$1" "$BASE" <<'PYEOF'
import json, sys
from pathlib import Path
pi0, out = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2])
c = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
c["models"]["policy_init"] = pi0
for o in c["league"]["opponents"]:
    if o["name"] == "pi0":
        o["path"] = pi0
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(c, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PYEOF
}

stamp "== 2. 小样本跑通（2 次迭代，很小的对局数；第二次迭代会同步第一次的在线重训，并做一次 16 局的评估）"
make_config runs/_rl_check/config.json
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads \
    $PY -m mjselfplay.train_rl --config runs/_rl_check/config.json --out-dir runs/_rl_check/run --max-iters 2 \
    --set rollout.seeds_per_iter=8 rollout.opponents_per_iter=1 rollout.encode_threads=$threads \
    schedule.eval_every=2 schedule.eval_seeds=4 schedule.eval_block=2 critic.device=cuda:1 $SETS
rm -rf runs/_rl_check

stamp "== 3. 主训练：$NAME（$threads 个 CPU 线程）"
make_config "runs/$NAME/config.json"
extra=()
[ -n "${ITERS:-}" ] && extra=(--max-iters "$ITERS")
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads \
    $PY -m mjselfplay.train_rl --config "runs/$NAME/config.json" --out-dir "runs/$NAME" --resume ${extra[@]+"${extra[@]}"} \
    --set rollout.encode_threads=$threads critic.device=cuda:1 $SETS >> "runs/$NAME.log" 2>&1
stamp "主训练结束，日志 runs/$NAME.log"

stamp "== 4. 打包"
stamp_name=$(date '+%Y%m%d_%H%M')
files=("runs/$NAME.log" "runs/$NAME/metrics.jsonl" "runs/$NAME/run_meta.json" "runs/$NAME/config.json" "runs/$NAME/last.pt")
last_vg=$(ls runs/$NAME/critics/vg_it*.pt 2>/dev/null | tail -1 || true)
last_vh=$(ls runs/$NAME/critics/vh_it*.pt 2>/dev/null | tail -1 || true)
last_snap=$(ls runs/$NAME/snapshots/it*.pt 2>/dev/null | tail -1 || true)
[ -n "$last_vg" ] && files+=("$last_vg" "$last_vh")
[ -n "$last_snap" ] && files+=("$last_snap")
tar czf "rl_results_${NAME}_${stamp_name}.tgz" "${files[@]}"
echo "结果包：training/selfplay/rl_results_${NAME}_${stamp_name}.tgz"
stamp "全部完成"
