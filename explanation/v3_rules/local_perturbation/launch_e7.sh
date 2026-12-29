#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/DannyMaque/explanation"
here="$PWD/v3_rules/local_perturbation"
result="$PWD/v3_rules/results/E7"
logs="$result/logs"
report="$PWD/../paper/data_summaries/20261204_rules_games/E7_local_perturbation"
py=python3
mkdir -p "$logs"

if [[ ${1:-} != --supervise ]]; then
    per_gpu=${1:-2}
    [[ $# -le 1 && $per_gpu =~ ^[1-9][0-9]*$ ]] || {
        echo "Usage: bash launch_e7.sh [WORKERS_PER_GPU]" >&2
        exit 2
    }
    exec 9>"$logs/launch.lock"
    flock -n 9 || { echo "E7 is running. See $logs/launch.log" >&2; exit 1; }
    nohup bash "$here/launch_e7.sh" --supervise "$per_gpu" >>"$logs/launch.log" 2>&1 </dev/null &
    echo "E7 supervisor PID $!   $logs/launch.log"
    exit 0
fi

per_gpu=$2
workers=$((2 * per_gpu))
models=()
if [[ -d "$PWD/runs/fix_4080/ai_models" ]]; then
    models=(--models "$PWD/runs/fix_4080/ai_models")
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-4}
export PYTHONPATH="$PWD/../training/selfplay${PYTHONPATH:+:$PYTHONPATH}"
# Honored by versions of the GPU engine supporting fixed-size graph replay.
export MJ_GRAPH_FIXED_BATCH=${MJ_GRAPH_FIXED_BATCH:-32}

generate() {
    "$py" -B tables.py "$here/configs/$1.json" "$result/$1/games" \
        --start "$2" --seeds "$3" --devices cuda:0 cuda:1 --workers-per-device "$per_gpu"
}
date
generate A_self 1450000000 125
generate B_s42 1451000000 63

pids=()
for ((gpu=0; gpu<2; gpu++)); do
    for ((slot=0; slot<per_gpu; slot++)); do
        worker=$((gpu * per_gpu + slot))
        CUDA_VISIBLE_DEVICES=$gpu nohup bash -eu -o pipefail -c '
            py=$1; here=$2; result=$3; worker=$4; workers=$5; shift 5
            for table in A_self B_s42; do
                cap=1000
                if [[ $table == B_s42 ]]; then cap=500; fi
                "$py" -B "$here/e7.py" sample --table "$table" --games "$result/$table/games" \
                    --out "$result/$table/roots" --device cuda:0 --worker-id "$worker" --workers "$workers" \
                    --walls 64 --per-game 2 --max-roots "$cap" --roots-per-batch 8 "$@"
            done
        ' e7-worker "$py" "$here" "$result" "$worker" "$workers" "${models[@]}" \
            >>"$logs/gpu${gpu}_w${slot}.log" 2>&1 </dev/null &
        pids+=("$!")
    done
done
failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
done
(( failed == 0 )) || { echo "Sample worker failed. Check $logs" >&2; exit 1; }

verify_count() {
    local status
    status=$("$py" -B "$here/e7.py" status --out "$result/$1/roots" --expect "$2")
    echo "$status"
    "$py" -c 'import json, sys; s=json.loads(sys.argv[1]); sys.exit(s["roots"] != s["expected_roots"])' "$status"
}
verify_count A_self 1000
verify_count B_s42 500
"$py" -B "$here/e7.py" summarize --roots "$result/A_self/roots" "$result/B_s42/roots" --out "$report"
echo "Summary written to $report"
date
