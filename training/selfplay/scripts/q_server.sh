#!/usr/bin/env bash
# 推演 Q（4080，q_v1）：段错误复现诊断 → 训练数据采集 → 测试集采集 → 训练 Q → 可靠性报告 → 对局评估 → 打包。
# 在 training/selfplay 目录执行：
#   nohup bash scripts/q_server.sh > runs/q_server.log 2>&1 &
# 做法见 training/selfplay/README.md「推演 Q（q_v1）」。中断后重跑同一条命令即续跑（每一步已有的结果跳过；采集按截止时刻续）。
# 环境变量：PY、COLLECT_HOURS（训练数据，默认 10）、TEST_HOURS（测试集，默认 1）、TRAIN_HOURS（默认 3）、
#           EVAL_SEEDS（对局评估的种子数，默认 6000，局数 = 4 倍；0 = 不评估）、REPRO=0（跳过段错误复现）
# 4080 上沿用 issue #10 的环境：PY=$HOME/DannyMaque/.venvs/calibrate-issue6/bin/python MJ_NO_CUDA_GRAPH=1
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-4}
PY=${PY:-python3}
COLLECT_HOURS=${COLLECT_HOURS:-10}
TEST_HOURS=${TEST_HOURS:-1}
TRAIN_HOURS=${TRAIN_HOURS:-3}
EVAL_SEEDS=${EVAL_SEEDS:-6000}
RUN=runs/q_v1
CFG=configs/q_v1.json
RL_V1=../../models/policy/rl_v1_20261019.pt
S42=../../models/baselines/mortal_s42/s42-inference.pth
threads=$(nproc)
mkdir -p "$RUN"
stamp() { echo "[$(date '+%F %T')] $*"; }
# shellcheck source=scripts/diag.sh
source scripts/diag.sh

stamp "== 1. 环境与前提"
pgrep -af "mjselfplay.train_rl|mjselfplay.paired|mjselfplay.qdata|mjselfplay.qmodel|mjeval" && { echo "已经有训练或评估在跑，先停掉"; exit 1; }
$PY -c "import torch; n = torch.cuda.device_count(); print('torch', torch.__version__, 'GPU 数', n); assert n >= 2, '需要两张卡'"
[ -f ../value/mjvalue/mjvalue_rs.so ] || { echo "缺少 mjvalue_rs.so：先在 training/value 运行 bash scripts/build_rust.sh"; exit 1; }
$PY -c "import sys; sys.path.insert(0, '.'); from mjselfplay import load_libriichi; assert hasattr(load_libriichi().arena, 'KyokuSim')" 2>/dev/null \
    || { stamp "编译补丁版 libriichi"; bash scripts/build_libriichi.sh; }
for f in "$RL_V1" ../../models/value/vg_v2_20261015.pt ../../models/value/vh_v2_20261016.pt ../../models/grp/grp_v1_20261013.pt \
         ../../models/baselines/mortal_community/mortal_582500.pth "$S42" ../../software/Model/checkpoint/model_bestpoint_danny.pth; do
    [ -f "$f" ] || { echo "缺少 $f"; exit 1; }
done
df -h runs | tail -1
diag_init "$RUN/diag"
cat "$RUN/diag/env.txt"
if [ "${SKIP_CHECK:-0}" != 1 ] && [ ! -f "$RUN/CHECK_DONE" ]; then
    stamp "单元测试（含很小的随机模型：采集 → 训练 → 报告 → 对局，约 5 分钟）"
    $PY -m unittest tests.test_q tests.test_selfplay.TraceTest tests.test_selfplay.BranchTest
    touch "$RUN/CHECK_DONE"
fi

stamp "== 2. 段错误复现诊断（issue #10 运气修正试跑的那段代码，限时 45 分钟；不影响后面的步骤）"
if [ "${REPRO:-1}" = 1 ] && [ ! -f "$RUN/diag/REPRO_DONE" ]; then
    if [ -d runs/eval/pilot/logs ]; then
        R=runs/eval/pilot_repro
        mkdir -p "$R"
        [ -e "$R/logs" ] || ln -s "$(realpath runs/eval/pilot/logs)" "$R/logs"
        [ -f runs/eval/pilot/summary.json ] && cp runs/eval/pilot/summary.json "$R/"
        rm -f "$R/pilot.json"
        modes=$(tr '\n' ',' < runs/eval/pilot/pilot_failed.txt 2>/dev/null | sed 's/,$//' || true)
        modes=${modes:-f0k4d8,f-1k4d8}
        stamp "复现档位 $modes（每个格式、每个挑战者 100 局；在 gdb 里跑，崩溃时打出原生调用栈）"
        # gdb 里直接看栈，不写可能几十 GB 的 core 文件（ulimit 只在这个子 shell 里生效）
        ( ulimit -c 0; DIAG_TIMEOUT=45m diag_gdb pilot_repro "$RUN/diag/pilot_repro.log" "$PY_EXE" -X faulthandler \
            -m mjeval.pilot --out "$R" --modes "$modes" --games 100 --reference rl_v1 ) \
            && stamp "复现：没有崩溃（结果 $R/pilot.json）" || stamp "复现：退出码 $?（诊断见 $RUN/diag/）"
        tail -5 "$RUN/diag/pilot_repro.log" || true
    else
        stamp "没有 runs/eval/pilot/logs（issue #10 试跑的牌谱），跳过"
    fi
    touch "$RUN/diag/REPRO_DONE"
fi

# 采集：到截止时刻为止；内存保护退出（75）后续采，崩溃最多重试 3 次
collect() {
    local split=$1 hours=$2
    shift 2
    local dl="$RUN/data/$split/deadline.txt"
    mkdir -p "$RUN/data/$split"
    [ -f "$dl" ] || $PY -c "import time; print(int(time.time() + $hours * 3600))" > "$dl"
    local end n=0 crashes=0 rc
    end=$(cat "$dl")
    while [ "$(date +%s)" -lt "$end" ] && [ ! -f "$RUN/data/$split/DISK_STOP" ]; do
        n=$((n + 1))
        rc=0
        RAYON_NUM_THREADS=$threads diag_run "qdata_${split}_$n" "$RUN/qdata_$split.log" \
            $PY -m mjselfplay.qdata --config "$CFG" --out "$RUN/data/$split" --deadline "$end" "$@" \
            --set collect.encode_threads=$threads || rc=$?
        if [ "$rc" -eq 0 ]; then
            break
        elif [ "$rc" -eq 75 ]; then
            stamp "$split 采集：内存保护退出，续采"
        else
            crashes=$((crashes + 1))
            stamp "$split 采集出错（退出码 $rc，第 $crashes 次），日志最后 30 行："
            tail -30 "$RUN/qdata_$split.log"
            [ "$crashes" -ge 3 ] && { stamp "连续出错 3 次，停止 $split 采集"; break; }
            sleep 30
        fi
    done
    stamp "$split：$(ls "$RUN/data/$split"/chunk_*.npz 2>/dev/null | wc -l) 个数据块，$(du -sh "$RUN/data/$split" | cut -f1)"
    grep "^轮 " "$RUN/qdata_$split.log" | tail -3 || true
}

stamp "== 3. 训练数据采集（$COLLECT_HOURS 小时；每个候选推演 2 次）"
collect train "$COLLECT_HOURS"

stamp "== 4. 测试集采集（$TEST_HOURS 小时；不确定局面等概率抽、每个候选推演 16 次，另存 V_g / V_h 的候选效用）"
collect test "$TEST_HOURS" --test

stamp "== 5. 训练 Q（$TRAIN_HOURS 小时，cuda:0；主干从 rl_v1 初始化）"
if [ ! -f "$RUN/q/TRAIN_DONE" ]; then
    rm -rf "$RUN/q"
    diag_run qtrain "$RUN/qtrain.log" $PY -m mjselfplay.qmodel train --data "$RUN/data/train" --init "$RL_V1" \
        --out "$RUN/q" --hours "$TRAIN_HOURS" --device cuda:0
    touch "$RUN/q/TRAIN_DONE"
fi
grep "== 验证" "$RUN/qtrain.log" | tail -5 || true

stamp "== 6. 可靠性报告（测试集）"
$PY -m mjselfplay.qmodel eval --q "$RUN/q/q_best.pt" --data "$RUN/data/test" --out "$RUN/q_report.md" --device cuda:0 \
    || stamp "报告出错（退出码 $?）"

stamp "== 7. 对局评估：rl_v1 与 rl_v1 + Q 换手，各 $((4 * EVAL_SEEDS)) 局，duplicate 1v3 对留出的 S42"
read -r go tau < <($PY - <<'PYEOF'
import json
r = json.load(open("runs/q_v1/q_report.json", encoding="utf-8"))
p = next(x for x in r["pick"] if x["tau"] == r["chosen_tau"])
print(1 if p["gain_mean"] - p["gain_ci95"] > 0 else 0, r["chosen_tau"])
PYEOF
) || { go=0; tau=0; }
if [ "$EVAL_SEEDS" -gt 0 ] && [ "$go" = 1 ]; then
    RAYON_NUM_THREADS=$threads diag_run eval "$RUN/eval.log" $PY -m mjselfplay.paired --champion "mortal:$S42" \
        --challenger rl_v1=policy:$RL_V1 --challenger "rl_v1_q=qrerank:$RL_V1::$RUN/q/q_best.pt::$tau" \
        --baseline rl_v1 --seeds "$EVAL_SEEDS" --out "$RUN/eval_s42" --devices cuda:0,cuda:1 --threads-per-device 2 \
        || stamp "评估出错（退出码 $?），日志 $RUN/eval.log；照常打包"
    cat "$RUN/eval_s42/summary.md" 2>/dev/null || true
else
    stamp "测试集上用 Q 换手没有显著收益（或 EVAL_SEEDS=0）：不做对局评估"
fi

stamp "== 8. 打包（不含数据块；数据留在 $RUN/data，之后训练下一版 Q 还要用）"
cat "$RUN"/diag/res_*.jsonl 2>/dev/null | gzip > "$RUN/diag/res_all.jsonl.gz" || true
$PY - <<'PYEOF' > "$RUN/data_stats.md" || true
import glob, numpy as np
for split in ("train", "test"):
    files = sorted(glob.glob(f"runs/q_v1/data/{split}/chunk_*.npz"))
    pos = games = unc = 0
    for f in files:
        with np.load(f) as z:
            pos += len(z["cand"]); games += int(z["n_games"]); unc += int(z["n_uncertain"])
    print(f"- {split}：{len(files)} 块、{pos} 个局面、{games} 局；每局（学习者一个座位）不确定局面 {unc / max(games, 1):.1f} 个")
PYEOF
cat "$RUN/data_stats.md"
mkdir -p "$RUN/eval_s42"
name="q_v1_$(date '+%Y%m%d_%H%M').tgz"
files=()
for f in runs/q_server.log "$RUN"/*.log "$RUN/q_report.md" "$RUN/q_report.json" "$RUN/data_stats.md" "$RUN/q/q_best.pt" \
         "$RUN/q/train_log.jsonl" "$RUN/q/trace" "$RUN/eval_s42" "$RUN/diag" "$RUN/data/train/config.json" \
         "$RUN/data/test/config.json" "$RUN/data/train/trace" "$RUN/data/test/trace" runs/eval/pilot_repro/pilot.json; do
    [ -e "$f" ] && files+=("$f")
done
tar czf "$name" --exclude "*/diag/res_*.jsonl" --exclude "*/diag/core.*" "${files[@]}"
echo "结果包：training/selfplay/$name（$(du -h "$name" | cut -f1)）"
stamp "全部完成"
