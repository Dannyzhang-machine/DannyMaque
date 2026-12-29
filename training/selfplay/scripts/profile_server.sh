#!/usr/bin/env bash
# 强化学习资源剖析：记录服务器硬件，跑几次与正式训练相同的迭代，同时每秒采样 CPU / 内存 / 磁盘 / 两张 GPU，
# 按训练阶段（对局、编码、打分、PPO、重训……）汇总"谁在忙、谁在等"，打包交回分析。在 training/selfplay 目录执行：
#   nohup bash scripts/profile_server.sh > runs/profile_server.log 2>&1 &
# 前提：正式训练已经停掉（pkill -f mjselfplay.train_rl），否则两者抢 CPU，测出来的数字没有意义；
#       runs/human_replay 已经建好（第一次跑 rl_server.sh 时建的）。
# 不碰 runs/rl_gae（正式训练的断点）：剖析写到单独的 runs/profile_<时间>/，从 π₀ = bc 出发，结束后只保留结果包。
# 默认 8 次迭代（随机种子固定，按第一轮的日志，第 2、5、8 次抽到"四席都是学习者"，样本最多、内存最高），
# 第 8 次后做一次 200 个种子（800 局）的评估，用来测评估的吞吐。约 30–40 分钟，内存峰值与正式训练相同（约 75 GB）。
# 环境变量：PY、PI0（默认 bc）、ITERS（默认 8）、GPUS（默认 0,1）、SETS（额外的 --set 覆盖项）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
PI0=${PI0:-../policy/runs/bc_b0_g/bc/best.pt}
ITERS=${ITERS:-8}
GPUS=${GPUS:-0,1}
SETS=${SETS:-}
threads=$(nproc)
STAMP=$(date '+%Y%m%d_%H%M')
OUT=runs/profile_$STAMP
mkdir -p "$OUT"
stamp() { echo "[$(date '+%F %T')] $*"; }

if pgrep -f "mjselfplay.train_rl" >/dev/null; then
    echo "正式训练还在跑（pgrep -af mjselfplay.train_rl 查看）：先 pkill -f mjselfplay.train_rl 停掉，再运行本脚本"
    exit 1
fi
[ -f runs/human_replay/meta.json ] || { echo "缺少 runs/human_replay：先运行一次 scripts/rl_server.sh 建人类轨迹缓存"; exit 1; }
[ -f "$PI0" ] || { echo "缺少初始策略 $PI0（PI0=...）"; exit 1; }

stamp "== 1. 服务器硬件与环境 → $OUT/inventory.txt"
(
    set +e +o pipefail  # 某条查询命令不存在或失败时照常往下记
    section() { echo; echo "## $*"; }
    section "时间 / 主机 / 代码"; date; hostname; uname -a; git rev-parse HEAD; git status --short | head -20
    section "CPU"; lscpu; echo "nproc: $threads"
    section "CPU 调频策略"; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c || echo "无"
    section "CPU 当前频率（MHz）"; grep MHz /proc/cpuinfo | awk '{print $4}' | sort -n | uniq -c | tail -5
    section "cgroup 限额（容器里时有用）"; cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max 2>/dev/null || echo "无 cgroup v2 限额"
    section "内存"; free -g; cat /proc/meminfo | head -20
    section "磁盘"; lsblk -d -o NAME,ROTA,SIZE,MODEL 2>/dev/null || true; df -h . runs/human_replay
    section "GPU"; nvidia-smi
    nvidia-smi --query-gpu=index,name,driver_version,memory.total,power.limit,clocks.max.sm,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current --format=csv
    section "GPU 拓扑"; nvidia-smi topo -m 2>/dev/null || true
    section "Python / torch"; $PY -c "import sys, torch; print(sys.version); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version()); print('torch 线程', torch.get_num_threads())"
    section "其他正在跑的进程（CPU 前 15）"; ps -eo pid,pcpu,pmem,rss,etime,comm --sort=-pcpu | head -16
) > "$OUT/inventory.txt" 2>&1
head -40 "$OUT/inventory.txt"

stamp "== 2. 剖析运行：$ITERS 次迭代（$threads 个 CPU 线程，GPU $GPUS）"
$PY - "$PI0" "$OUT/config.json" <<'PYEOF'
import json, sys
from pathlib import Path
pi0, out = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2])
c = json.loads(Path("configs/rl_default.json").read_text(encoding="utf-8"))
c["models"]["policy_init"] = pi0
for o in c["league"]["opponents"]:
    if o["name"] == "pi0":
        o["path"] = pi0
out.write_text(json.dumps(c, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PYEOF
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads \
    $PY -m mjselfplay.train_rl --config "$OUT/config.json" --out-dir "$OUT/run" --max-iters "$ITERS" \
    --set rollout.encode_threads=$threads critic.device=cuda:1 schedule.eval_every=$ITERS schedule.eval_seeds=200 \
    $SETS > "$OUT/train.log" 2>&1 &
TRAIN_PID=$!
$PY -m mjselfplay.resmon sample --pid "$TRAIN_PID" --out "$OUT/res.jsonl" &
MON_PID=$!
set +e
wait "$TRAIN_PID"
STATUS=$?
set -e
wait "$MON_PID" || true
tail -20 "$OUT/train.log"
[ "$STATUS" -eq 0 ] || stamp "!! 训练进程退出码 $STATUS（日志 $OUT/train.log），仍然打包已有的采样"

stamp "== 3. 汇总"
$PY -m mjselfplay.resmon summary --metrics "$OUT/run/metrics.jsonl" --res "$OUT/res.jsonl" --out "$OUT/summary.md" || true

stamp "== 4. 打包（不含权重）"
cp "$OUT/run/metrics.jsonl" "$OUT/run/run_meta.json" "$OUT/" 2>/dev/null || true
rm -rf "$OUT/run"
tar czf "profile_results_${STAMP}.tgz" "$OUT"
echo "结果包：training/selfplay/profile_results_${STAMP}.tgz（约几 MB）"
stamp "全部完成。正式训练要接着跑：nohup bash scripts/rl_server.sh > runs/rl_server.log 2>&1 &（自动从 runs/rl_gae/last.pt 续训）"
