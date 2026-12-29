#!/usr/bin/env bash
# rl_v5 两台对比：ARM=a（3090 Ti，不分叉）与 ARM=b（4080，高风险局面分叉、约占 15% 时间），其余配方相同：
# 从 rl_v1 起、有效批约 6.5 万（512 × 累积 128）、每次迭代 768 局、lr 5e-5、KL 0.03、EMA 0.98、人类分片只用前 8 个。
# 在 training/selfplay 目录执行：
#   ARM=a nohup bash scripts/rl_v5_server.sh > runs/rl_v5a_server.log 2>&1 &      # 3090 Ti
#   ARM=b nohup bash scripts/rl_v5_server.sh > runs/rl_v5b_server.log 2>&1 &      # 4080
# 做法见 training/selfplay/README.md「第五轮 rl_v5」。步骤：
#   1. 重新编译两个 Rust 扩展（不再用 mimalloc，libriichi 补丁 4）并检查；
#   2. 单元测试 + 真实配置 2 次完整迭代（顺便看显存、内存是否放得下，第 2 次迭代与后台重训并行）；
#   3. 训练 HOURS 小时（截止时刻写进 runs/rl_v5<arm>/deadline.txt；内存保护退出或崩溃后自动续训）；
#   4. 资源汇总；5. rl_v1 与本台模型对 S42 配对评估（两台用同一组牌山，结果可以跨台配对）；
#   6. （ARM=b）段错误复现：在 gdb 里重跑 issue #10 崩过的运气修正档位，确认换分配器后不再崩；7. 打包。
# 中途整个脚本被打断时重跑同一条命令：沿用原截止时刻接着练；已过截止时刻就直接做评估。
# 环境变量：PY、HOURS（默认 18）、EVAL_SEEDS（默认 8000，局数 = 4 倍）、GPUS（默认 0,1）、SETS（额外的 --set 覆盖项）、
#           SKIP_CHECK=1（跳过第 2 步）、REPRO=0（跳过第 6 步）
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
# glibc 每个线程一块堆；Rust 扩展现在也用 glibc 的 malloc
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-4}
ARM=${ARM:?设 ARM=a（3090 Ti，不分叉）或 ARM=b（4080，分叉）}
case "$ARM" in a|b) ;; *) echo "ARM 只能是 a 或 b"; exit 1 ;; esac
PY=${PY:-python3}
HOURS=${HOURS:-18}
EVAL_SEEDS=${EVAL_SEEDS:-8000}
GPUS=${GPUS:-0,1}
SETS=${SETS:-}
NAME=rl_v5$ARM
BASE=configs/$NAME.json
S42=../../models/baselines/mortal_s42/s42-inference.pth
HUMAN=runs/human_replay
threads=$(nproc)
RUN=runs/$NAME
mkdir -p "$RUN"
stamp() { echo "[$(date '+%F %T')] $*"; }
# shellcheck source=scripts/diag.sh
source scripts/diag.sh

stamp "== 1. 环境、前提与 Rust 扩展（$BASE → $RUN）"
pgrep -af "mjselfplay.train_rl|mjselfplay.paired|mjselfplay.qdata|mjselfplay.qmodel|mjeval" \
    && { echo "已经有训练或评估在跑，先停掉（上面是进程）"; exit 1; }
$PY -c "import torch; n = torch.cuda.device_count(); print('torch', torch.__version__, 'GPU 数', n); assert n >= 2, '需要两张卡'"
for f in ../../models/policy/rl_v1_20261019.pt ../../models/policy/pi0_bc_20261016.pt ../../models/value/vg_v2_20261015.pt \
         ../../models/value/vh_v2_20261016.pt ../../models/grp/grp_v1_20261013.pt \
         ../../models/baselines/mortal_community/mortal_582500.pth "$S42" \
         ../../software/Model/checkpoint/model_bestpoint_danny.pth; do
    [ -f "$f" ] || { echo "缺少 $f"; exit 1; }
done
# 人类轨迹分片：两台都只用前 8 个（critic.human_max_shards）。4080 上没有完整缓存，按 issue 从 3090 拷前 8 个分片
nshard=$(find "$HUMAN" -maxdepth 1 -name 'shard_*.pt' 2>/dev/null | wc -l)
[ "$nshard" -ge 8 ] || { echo "$HUMAN 里只有 $nshard 个分片，至少要前 8 个（shard_00000 … shard_00007）"; exit 1; }
# 换掉 mimalloc 之后两个扩展都要重新编译；已经是新版本（库里没有 mimalloc）就跳过。
# cargo 在 ~/.cargo 或仓库根目录的 .cargo / .rustup（之前在服务器上编译过）
if ! command -v cargo >/dev/null 2>&1; then
    if [ -x "$HOME/.cargo/bin/cargo" ]; then
        export PATH="$HOME/.cargo/bin:$PATH"
    elif [ -x ../../.cargo/bin/cargo ]; then
        export PATH="$(realpath ../../.cargo/bin):$PATH" CARGO_HOME="$(realpath ../../.cargo)"
        [ -d ../../.rustup ] && export RUSTUP_HOME="$(realpath ../../.rustup)"
    fi
fi
need_build() { [ ! -f "$1" ] || grep -aq "mi_thread_init" "$1"; }
if need_build ../value/mjvalue/mjvalue_rs.so; then
    stamp "编译 mjvalue_rs（系统分配器）"
    (cd ../value && PY=$PY bash scripts/build_rust.sh)
fi
if need_build mjselfplay/libriichi.so; then
    stamp "编译 libriichi（系统分配器）"
    PY=$PY bash scripts/build_libriichi.sh
fi
for so in ../value/mjvalue/mjvalue_rs.so mjselfplay/libriichi.so; do
    grep -aq "mi_thread_init" "$so" && { echo "$so 里仍有 mimalloc"; exit 1; }
done
$PY -c "import sys; sys.path.insert(0, '.'); from mjselfplay import load_libriichi; assert hasattr(load_libriichi().arena, 'KyokuSim'), 'libriichi 缺 KyokuSim'"
diag_init "$RUN/diag"
cat "$RUN/diag/env.txt"

if [ "${SKIP_CHECK:-0}" != 1 ] && [ ! -f "$RUN/last.pt" ]; then
    stamp "== 2. 开训前检查：单元测试（约 6 分钟）+ 真实配置 2 次完整迭代（约 6–10 分钟）"
    $PY -m unittest tests.test_selfplay.BranchTest tests.test_selfplay.PPOTest tests.test_selfplay.AccumTest \
        tests.test_selfplay.TraceTest tests.test_selfplay.ResmonTest tests.test_selfplay.AdvantageTest \
        tests.test_selfplay.SplitTest tests.test_selfplay.GraphTest tests.test_selfplay.RobustnessTest
    rm -rf "runs/_${NAME}_check"
    # 完整的两次迭代（不缩小局数）：显存、内存放不放得下在这里就能看出来；
    # 第 2 次迭代对局时场况模型在后台重训，正是 rl_v5 3090 第 1 次出错的情形
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads \
        $PY -m mjselfplay.train_rl --config "$BASE" --out-dir "runs/_${NAME}_check" --max-iters 2 \
        --set rollout.encode_threads=$threads critic.device=cuda:1 $SETS
    ARM=$ARM CHECK="runs/_${NAME}_check" $PY - <<'PYEOF'
import json, os
d = os.environ["CHECK"]
rec = [json.loads(l) for l in open(f"{d}/metrics.jsonl", encoding="utf-8")][-1]
meta = json.load(open(f"{d}/run_meta.json", encoding="utf-8"))
g = rec["grad_noise"]
print("检查：对局", rec["games"], "局、样本", rec["samples"], "；用时", round(rec["sec_total"]), "秒（对局", round(rec["sec_play"]),
      "秒）；内存", round(rec["rss_gb"], 1), "GB、可用", round(rec["ram_available_gb"]), "GB；CUDA Graph", meta.get("cuda_graph"),
      "；有效批", g.get("b_big"), "×", g.get("steps"), "次更新")
assert meta.get("cuda_graph"), "CUDA Graph 没有打开（环境里有 MJ_NO_CUDA_GRAPH？）"
assert g.get("steps", 0) >= 1, "梯度累积 / 噪声尺度没有记录"
if os.environ["ARM"] == "b":
    b, s = rec["branch"], rec["split_grad"]
    print("推演", b.get("positions"), "个局面（高风险", b.get("stakes"), "个可选）、", round(b["seconds"]), "秒（上限",
          round(b["seconds_limit"] or 0), "秒），失败", b["errors"], "；分项诊断", s.get("n_half"), "× 2 个局面")
    assert b.get("positions", 0) > 0 and b["errors"] <= 0.05 * max(1, b["jobs"]), "推演没有跑起来或失败太多"
    assert s.get("n_half", 0) > 0, "分项诊断没有记录"
    assert b.get("vs_gae"), "GAE 与推演的比较没有记录"
else:
    assert not rec["branch"], "ARM=a 不应该推演"
PYEOF
    ls "runs/_${NAME}_check/trace/"
    rm -rf "runs/_${NAME}_check"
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
        # Rust 的调用栈一帧两行，会把真正的报错挤出去：先去掉栈帧再取最后 40 行
        stamp "第 $n 段：训练出错（退出码 $rc，第 $crashes 次），日志最后 40 行（去掉 Rust 栈帧）："
        tail -2000 "$RUN.log" | grep -vE '^ +[0-9]+: |^ +at ' | tail -40
        # 卡死看门狗（schedule.hang_exit_minutes）退出时日志里没有报错，栈在 faulthandler.log 里
        if tail -400 "$RUN/trace/faulthandler.log" 2>/dev/null | grep -q "^Timeout"; then
            echo "（看门狗：迭代卡住超过 hang_exit_minutes 分钟后退出；各线程的栈见 $RUN/trace/faulthandler.log）"
        fi
        if [ "$crashes" -ge 3 ]; then
            stamp "连续出错 3 次，停止训练（诊断在 $RUN/diag/）；仍然评估已有的 EMA"
            break
        fi
        sleep 30
    fi
done
it=$($PY -c "import torch; print(torch.load('$RUN/last.pt', map_location='cpu', weights_only=False)['iteration'])")
cp "$RUN/ema_last.pt" "$RUN/${NAME}_ema_final.pt"
stamp "训练结束：到第 $it 次迭代（共 $n 段，出错 $crashes 次）"
grep "^it \|推演 \|梯度噪声\|分项" "$RUN.log" | tail -12 || true

stamp "== 4. 资源与阶段汇总"
cat "$RUN"/diag/res_train_*.jsonl > "$RUN/diag/res_train_all.jsonl" 2>/dev/null || true
$PY -m mjselfplay.resmon summary --metrics "$RUN/metrics.jsonl" --res "$RUN/diag/res_train_all.jsonl" \
    --threads "$RUN/trace/threads.json" --out "$RUN/diag/resource_summary.md" > /dev/null || echo "资源汇总失败（不影响结果）"
head -30 "$RUN/diag/resource_summary.md" || true

stamp "== 5. 配对评估：rl_v1 与 $NAME（EMA）各 $((4 * EVAL_SEEDS)) 局，duplicate 1v3 对留出的 S42（两台同一组牌山）"
CUDA_VISIBLE_DEVICES=$GPUS RAYON_NUM_THREADS=$threads diag_run eval "$RUN.eval.log" \
    $PY -m mjselfplay.paired --champion "mortal:$S42" \
    --challenger rl_v1=policy:../../models/policy/rl_v1_20261019.pt \
    --challenger "$NAME"=policy:"$RUN/${NAME}_ema_final.pt" \
    --baseline rl_v1 --seeds "$EVAL_SEEDS" --out "$RUN/eval_s42" --devices cuda:0,cuda:1 --threads-per-device 2 \
    || stamp "评估出错（退出码 $?），日志 $RUN.eval.log；照常打包"
cat "$RUN/eval_s42/summary.md" 2>/dev/null || true

if [ "$ARM" = b ] && [ "${REPRO:-1}" = 1 ] && [ ! -f "$RUN/diag/REPRO_DONE" ]; then
    stamp "== 6. 段错误复现（issue #10 运气修正试跑崩过的档位，限时 30 分钟；换分配器后应当不再崩）"
    if [ -d runs/eval/pilot/logs ]; then
        R=runs/eval/pilot_repro_v5
        mkdir -p "$R"
        [ -e "$R/logs" ] || ln -s "$(realpath runs/eval/pilot/logs)" "$R/logs"
        [ -f runs/eval/pilot/summary.json ] && cp runs/eval/pilot/summary.json "$R/"
        rm -f "$R/pilot.json"
        modes=$(tr '\n' ',' < runs/eval/pilot/pilot_failed.txt 2>/dev/null | sed 's/,$//' || true)
        modes=${modes:-f0k4d8,f-1k4d8}
        ( ulimit -c 0; DIAG_TIMEOUT=30m diag_gdb pilot_repro "$RUN/diag/pilot_repro.log" "$PY_EXE" -X faulthandler \
            -m mjeval.pilot --out "$R" --modes "$modes" --games 100 --reference rl_v1 ) \
            && stamp "复现：没有崩溃（档位 $modes）" || stamp "复现：退出码 $?（诊断见 $RUN/diag/）"
        tail -5 "$RUN/diag/pilot_repro.log" || true
    else
        stamp "没有 runs/eval/pilot/logs（issue #10 试跑的牌谱），跳过"
    fi
    touch "$RUN/diag/REPRO_DONE"
fi

stamp "== 7. 打包"
pkg="${NAME}_$(date '+%Y%m%d_%H%M').tgz"
gzip -kf "$RUN/diag/res_train_all.jsonl" 2>/dev/null || true
# 每 50 次迭代的 EMA 快照一起带回（之后可以在同样的迭代数上比较两台）
files=()
shopt -s nullglob
for f in "$RUN.log" "$RUN.eval.log" "$RUN/metrics.jsonl" "$RUN/run_meta.json" "$RUN/config.json" "$RUN/eval_s42" \
         "$RUN/${NAME}_ema_final.pt" "$RUN/trace" "$RUN/diag/env.txt" "$RUN/diag/resource_summary.md" \
         "$RUN/diag/res_train_all.jsonl.gz" "$RUN"/diag/crash_* "$RUN"/diag/pilot_repro* \
         "$RUN"/snapshots/it*[05]0_ema.pt; do
    [ -e "$f" ] && files+=("$f")
done
shopt -u nullglob
tar czf "$pkg" "${files[@]}"
echo "结果包：training/selfplay/$pkg（$(du -h "$pkg" | cut -f1)）"
stamp "全部完成"
