#!/usr/bin/env bash
# Directly supervised evening run. Does not overwrite the October experiments.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ARM:?a or b}" "${PY:?absolute Python path}"
case "$ARM" in a|b) ;; *) exit 2;; esac
export PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=4 MJ_SERIAL_CUDA=1
unset MJ_NO_CUDA_GRAPH
RUN="runs/rl_v5${ARM}_20261109"
mkdir -p "$RUN"
source scripts/diag.sh
diag_init "$RUN/diag"
cp "configs/rl_v5${ARM}.json" "$RUN/input_config.json"
git diff -- mjselfplay tests > "$RUN/working_tree.patch"
END=$(date -d '2026-11-09 20:30:00 +0800' +%s)
echo "$END" > "$RUN/deadline.txt"
echo "Training cutoff: $(date -d "@$END" -Is); evening evaluation: 4000 seeds per model"
threads=$(nproc)
# Keep the training recipe unchanged. The watchdog is shorter for supervised runs.
overrides=(rollout.encode_threads="$threads" critic.device=cuda:1 schedule.hang_exit_minutes=12)
rc=0
RAYON_NUM_THREADS=$threads diag_run check "$RUN.log" \
    "$PY" -m mjselfplay.train_rl --config "configs/rl_v5${ARM}.json" --out-dir "$RUN" \
    --max-iters 2 --set "${overrides[@]}" || rc=$?
if [ "$rc" != 0 ]; then echo "CHECK_FAILED=$rc"; exit "$rc"; fi
"$PY" - "$RUN" "$ARM" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
rows = [json.loads(s) for s in (p / 'metrics.jsonl').read_text().splitlines()]
assert len(rows) == 2 and rows[-1]['iteration'] == 2
assert all(r['games'] == 768 and r['grad_noise']['steps'] > 0 for r in rows)
assert json.loads((p / 'run_meta.json').read_text())['cuda_graph']
if sys.argv[2] == 'b':
    assert all(r['branch']['positions'] > 0 and r['branch']['errors'] == 0 for r in rows)
    assert all(r['split_grad'].get('n_half', 0) > 0 for r in rows)
print('FULL_CONFIG_CHECK_PASSED', flush=True)
PY
for attempt in 1 2 3; do
    [ "$(date +%s)" -lt "$END" ] || break
    rc=0
    RAYON_NUM_THREADS=$threads diag_run "train_$attempt" "$RUN.log" \
        "$PY" -m mjselfplay.train_rl --config "configs/rl_v5${ARM}.json" --out-dir "$RUN" \
        --resume --deadline "$END" --set "${overrides[@]}" || rc=$?
    [ "$rc" == 0 ] && break
    echo "TRAIN_EXIT=$rc attempt=$attempt"
    [ "$rc" == 75 ] || exit "$rc"
done
cp "$RUN/ema_last.pt" "$RUN/evening_ema.pt"
echo "EVENING_EVAL_START $(date -Is)"
RAYON_NUM_THREADS=$threads diag_run eval "$RUN.eval.log" \
    "$PY" -m mjselfplay.paired \
    --champion mortal:../../models/baselines/mortal_s42/s42-inference.pth \
    --challenger rl_v1=policy:../../models/policy/rl_v1_20261019.pt \
    --challenger "rl_v5${ARM}=policy:$RUN/evening_ema.pt" \
    --baseline rl_v1 --seeds 4000 --seed-start 6000000 \
    --out "$RUN/eval_s42" --devices cuda:0,cuda:1 --threads-per-device 2
echo "EVENING_DONE $(date -Is)"
