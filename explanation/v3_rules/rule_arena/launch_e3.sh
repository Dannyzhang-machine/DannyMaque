#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
logs="$HERE/../results/E3/logs"
PY=${PY:-python3}
per_gpu=${1:-${WORKERS_PER_GPU:-2}}
rayon=${2:-${RAYON:-4}}
[[ $per_gpu =~ ^[1-9][0-9]*$ && $rayon =~ ^[1-9][0-9]*$ ]] || {
    echo "Usage: bash launch_e3.sh [positive WORKERS_PER_GPU] [positive RAYON]" >&2
    exit 2
}
[[ -f "$HERE/lib/libriichi.so" ]] || { echo "Run build_rules_lib.sh first" >&2; exit 1; }
mkdir -p "$logs"
# Inherited by all workers; a second launch cannot start overlapping pools.
exec 9>"$logs/launch.lock"
flock -n 9 || { echo "An E3 launch is active; see $logs/pids.txt" >&2; exit 1; }
report="$HERE/../../../paper/data_summaries/20261204_rules_games/E3_rule_variants"
if [[ ! -e "$report/README.md" ]]; then
    mkdir -p "$report"
    cp "$HERE/E3_rule_variants/README.md" "$report/README.md"
fi
: > "$logs/pids.txt"
for gpu in 0 1; do
    for ((slot=0; slot<per_gpu; slot++)); do
        worker=$((gpu * per_gpu + slot))
        CUDA_VISIBLE_DEVICES=$gpu RAYON_NUM_THREADS=$rayon MJ_GRAPH_FIXED_BATCH=${MJ_GRAPH_FIXED_BATCH:-32} \
        nohup "$PY" -B -u "$HERE/arena_rules.py" --gpu 0 --worker-id "$worker" --workers "$((per_gpu * 2))" \
            >> "$logs/gpu${gpu}_w${slot}.log" 2>&1 < /dev/null &
        echo "$!" >> "$logs/pids.txt"
    done
done
echo "Worker PIDs in $logs/pids.txt"
