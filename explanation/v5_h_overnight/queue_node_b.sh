#!/usr/bin/env bash
# Overnight H-batch supervisor on node-b (2x 3090 Ti).
# Waits cleanly for G1b DONE, then executes in order until Beijing 2026-12-07 08:45:00:
#   1) H3b: q_g1b vs Strong-10 (21 directed cells, 200 walls x 4 rot = 16,800 games, ~2.2h)
#   2) H5a: E7 local perturbation against zero-contact mortal_298k (500 roots x 64 walls, ~1.5h)
#   3) H5b: F2 non-it240 mixed lineups walls 300..599 filler until 08:45:00 BJ
set -euo pipefail

REPO="$HOME/DannyMaque"
PY="${PY:-python3}"
HDIR="$REPO/explanation/v5_h_overnight"
RES="$HDIR/results"
LOG="$RES/node_b_queue.log"
G1B_DONE="$REPO/explanation/v3_rules/results/G1b/attack_it240_from_it240/DONE"
G1B_CKPT="$REPO/explanation/v3_rules/results/G1b/attack_it240_from_it240/training/snapshots/it00150.pt"
DEADLINE=$(date -d "2026-12-07 08:45:00" +%s)

mkdir -p "$RES/logs"
exec 9>"$RES/node_b_queue.lock"
flock -n 9 || { echo "node-b H-queue already running" >&2; exit 1; }

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MJ_GRAPH_FIXED_BATCH=32
export PYTHONPATH="$REPO/training/selfplay${PYTHONPATH:+:$PYTHONPATH}"

log "H-queue armed on node-b; deadline=$(date -d "@$DEADLINE" '+%F %T %Z') (epoch $DEADLINE)"

# 0. Wait for G1b completion without interfering with GPUs
while [[ ! -f "$G1B_DONE" ]] || pgrep -f "g1b_attack_it240" >/dev/null 2>&1; do
    if (( $(date +%s) >= DEADLINE )); then
        log "Deadline reached while waiting for G1b; exiting."
        exit 0
    fi
    sleep 60
done
log "G1b DONE detected; sleeping 15s for GPU cleanup..."
sleep 15

run_arena() {
    local tag="$1"; shift
    local per_gpu=3 rayon=3
    local pids=()
    for gpu in 0 1; do
        for ((slot=0; slot<per_gpu; slot++)); do
            local worker=$((gpu * per_gpu + slot))
            CUDA_VISIBLE_DEVICES=$gpu RAYON_NUM_THREADS=$rayon \
            "$PY" -B -u "$HDIR/arena_h.py" --gpu 0 --worker-id "$worker" --workers $((per_gpu * 2)) \
                --deadline-epoch "$DEADLINE" "$@" >> "$RES/logs/${tag}_gpu${gpu}_w${slot}.log" 2>&1 &
            pids+=("$!")
        done
    done
    local failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    return $failed
}

# 1. H3b: q_g1b vs Strong-10 (21 directed cells, 200 walls)
if (( $(date +%s) < DEADLINE )) && [[ ! -f "$RES/H3b_q_g1b/DONE" ]]; then
    if [[ ! -f "$G1B_CKPT" ]]; then
        G1B_CKPT="$REPO/explanation/v3_rules/results/G1b/attack_it240_from_it240/training/last.pt"
    fi
    log "START H3b (q_g1b=$G1B_CKPT vs Strong-10, 21 cells x 200 walls)"
    run_arena "H3b" --mode h3b_g1b --out "$RES/H3b_q_g1b" \
        --challenger-name q_g1b --challenger-ckpt "$G1B_CKPT"
    if (( $(date +%s) < DEADLINE )); then
        touch "$RES/H3b_q_g1b/DONE"
        log "DONE H3b (complete)"
    else
        log "STOP H3b at deadline"
    fi
fi

# 2. H5a: E7 local perturbation against zero-contact mortal_298k (500 roots x 64 walls)
rem=$(( DEADLINE - $(date +%s) ))
if (( rem > 900 )) && [[ ! -f "$RES/H5a_e7_m298k/DONE" ]]; then
    log "START H5a (E7 local perturbation it240 vs 3x m298k, 500 roots x 64 walls; rem=${rem}s)"
    E7DIR="$REPO/explanation/v3_rules/local_perturbation"
    E7OUT="$RES/H5a_e7_m298k"
    mkdir -p "$E7OUT"
    cd "$REPO/explanation"
    timeout --signal=TERM "$rem" "$PY" -B tables.py "$E7DIR/configs/C_m298k.json" "$E7OUT/games" \
        --start 1452000000 --seeds 63 --devices cuda:0 cuda:1 --workers-per-device 2 \
        >> "$RES/logs/H5a_tables.log" 2>&1 || true

    rem=$(( DEADLINE - $(date +%s) ))
    if (( rem > 300 )); then
        pids=()
        for gpu in 0 1; do
            for slot in 0 1; do
                worker=$((gpu * 2 + slot))
                CUDA_VISIBLE_DEVICES=$gpu RAYON_NUM_THREADS=4 \
                timeout --signal=TERM "$rem" "$PY" -B "$E7DIR/e7.py" sample \
                    --table C_m298k --games "$E7OUT/games" --out "$E7OUT/roots" \
                    --device cuda:0 --worker-id "$worker" --workers 4 \
                    --walls 64 --per-game 2 --max-roots 500 --roots-per-batch 8 \
                    >> "$RES/logs/H5a_gpu${gpu}_w${slot}.log" 2>&1 &
                pids+=("$!")
            done
        done
        for pid in "${pids[@]}"; do wait "$pid" || true; done
        # Summarize whatever roots completed (all 500 if finished before deadline)
        "$PY" -B "$E7DIR/e7.py" summarize --roots "$E7OUT/roots" --out "$E7OUT/summary" \
            >> "$RES/logs/H5a_summary.log" 2>&1 || true
    fi
    if (( $(date +%s) < DEADLINE )); then
        touch "$RES/H5a_e7_m298k/DONE"
        log "DONE H5a (complete)"
    else
        log "STOP H5a at deadline"
    fi
fi

# 3. H5b: F2 non-it240 mixed lineups walls 300..599 filler until deadline
if (( $(date +%s) < DEADLINE )) && [[ ! -f "$RES/H5b_f2_non_it240/DONE" ]]; then
    log "START H5b (F2 non-it240 lineups walls 300..599 filler until deadline)"
    run_arena "H5b" --mode h4_f2_non_it240 --out "$RES/H5b_f2_non_it240" \
        --lineups "$HDIR/lineups.json"
    if (( $(date +%s) < DEADLINE )); then
        touch "$RES/H5b_f2_non_it240/DONE"
        log "DONE H5b (complete)"
    else
        log "STOP H5b cleanly at deadline"
    fi
fi

touch "$RES/CAMPUS70_ALL_DONE"
log "node-b H-queue finished cleanly."
