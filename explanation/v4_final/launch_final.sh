#!/usr/bin/env bash
# Usage: bash launch_final.sh [WORKERS_PER_GPU=3] [RAYON=3]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
logs="$HERE/results/logs"
PY=${PY:-python3}
per_gpu=${1:-3}
rayon=${2:-3}
[[ $per_gpu =~ ^[1-9][0-9]*$ && $rayon =~ ^[1-9][0-9]*$ ]] || { echo "bad arguments" >&2; exit 2; }
mkdir -p "$logs"
exec 9>"$logs/launch.lock"
flock -n 9 || { echo "A launch is active; see $logs/pids.txt" >&2; exit 1; }
: > "$logs/pids.txt"
stamp=$(date +%Y%m%d_%H%M%S)
for gpu in 0 1; do
    for ((slot=0; slot<per_gpu; slot++)); do
        worker=$((gpu * per_gpu + slot))
        CUDA_VISIBLE_DEVICES=$gpu RAYON_NUM_THREADS=$rayon MJ_GRAPH_FIXED_BATCH=${MJ_GRAPH_FIXED_BATCH:-32} \
        nohup "$PY" -B -u "$HERE/arena_final.py" --gpu 0 --worker-id "$worker" --workers "$((per_gpu * 2))" \
            >> "$logs/gpu${gpu}_w${slot}.log" 2>&1 < /dev/null &
        echo "$!" >> "$logs/pids.txt"
    done
done
echo "$stamp launched $((per_gpu*2)) workers (rayon $rayon): $(tr '\n' ' ' < "$logs/pids.txt")" | tee -a "$logs/launches.txt"
