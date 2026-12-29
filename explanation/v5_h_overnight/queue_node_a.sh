#!/usr/bin/env bash
# Overnight H-batch supervisor on node-a (2x 4080/4080S).
# Waits cleanly for G1a DONE, then executes in order until Beijing 2026-12-07 08:45:00:
#   1) H2: strict delta_signal + alpha_target after swapping opponents’ scores (~20 min)
#   2) H3a: q_g1a vs Strong-10 (21 directed cells, 200 walls x 4 rot = 16,800 games, ~2.5h)
#   3) H4: F2 mixed lineups walls 300..599 (24 it240 lineups first, then remaining 24)
set -euo pipefail

REPO="$HOME/DannyMaque"
PY="${PY:-python3}"
HDIR="$REPO/explanation/v5_h_overnight"
RES="$HDIR/results"
LOG="$RES/node_a_queue.log"
G1A_DONE="$REPO/explanation/v3_rules/results/G1a/attack_furo_from_pi0/DONE"
G1A_CKPT="$REPO/explanation/v3_rules/results/G1a/attack_furo_from_pi0/training/snapshots/it00150.pt"
DEADLINE=$(date -d "2026-12-07 08:45:00" +%s)

mkdir -p "$RES/logs"
exec 9>"$RES/node_a_queue.lock"
flock -n 9 || { echo "node-a H-queue already running" >&2; exit 1; }

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MJ_GRAPH_FIXED_BATCH=32

log "H-queue armed on node-a; deadline=$(date -d "@$DEADLINE" '+%F %T %Z') (epoch $DEADLINE)"

# 0. Wait for G1a completion without interfering with GPUs
while [[ ! -f "$G1A_DONE" ]] || pgrep -f "g1a_positive_control" >/dev/null 2>&1; do
    if (( $(date +%s) >= DEADLINE )); then
        log "Deadline reached while waiting for G1a; exiting."
        exit 0
    fi
    sleep 60
done
log "G1a DONE detected; sleeping 15s for GPU cleanup..."
sleep 15

# Helper: run 2 GPUs x 3 workers of arena_h.py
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

# 1. H2: strict G4 channel probes
if (( $(date +%s) < DEADLINE )) && [[ ! -f "$RES/H2_channels/DONE" ]]; then
    log "START H2 strict channel probes (delta_signal + score-swap alpha_target)"
    CUDA_VISIBLE_DEVICES=0 RAYON_NUM_THREADS=4 "$PY" -B -u \
        "$REPO/explanation/v3_rules/reanalysis/h2_strict_channels.py" \
        --games-dir "$REPO/explanation/v3_rules/results/E7/A_self/games" \
        --out "$RES/H2_channels" --device cuda:0 \
        --max-games 500 --max-riichi 2000 --max-call 3000 --max-swap 3000 \
        >> "$RES/logs/H2_channels.log" 2>&1
    touch "$RES/H2_channels/DONE"
    log "DONE H2"
fi

# 2. H3a: q_g1a vs Strong-10 (21 directed cells, 200 walls)
if (( $(date +%s) < DEADLINE )) && [[ ! -f "$RES/H3a_q_g1a/DONE" ]]; then
    if [[ ! -f "$G1A_CKPT" ]]; then
        G1A_CKPT="$REPO/explanation/v3_rules/results/G1a/attack_furo_from_pi0/training/last.pt"
    fi
    log "START H3a (q_g1a=$G1A_CKPT vs Strong-10, 21 cells x 200 walls)"
    run_arena "H3a" --mode h3a_g1a --out "$RES/H3a_q_g1a" \
        --challenger-name q_g1a --challenger-ckpt "$G1A_CKPT"
    if (( $(date +%s) < DEADLINE )); then
        touch "$RES/H3a_q_g1a/DONE"
        log "DONE H3a (complete)"
    else
        log "STOP H3a at deadline"
    fi
fi

# 3. H4: F2 mixed lineups walls 300..599 (24 it240 lineups first, then remaining 24)
if (( $(date +%s) < DEADLINE )) && [[ ! -f "$RES/H4_f2_ext/DONE" ]]; then
    log "START H4 (F2 mixed lineups walls 300..599, it240-first, until deadline)"
    run_arena "H4" --mode h4_f2_it240_first --out "$RES/H4_f2_ext" \
        --lineups "$REPO/explanation/v4_final/lineups.json"
    if (( $(date +%s) < DEADLINE )); then
        touch "$RES/H4_f2_ext/DONE"
        log "DONE H4 (all 48 lineups reached 600 walls!)"
    else
        log "STOP H4 cleanly at deadline"
    fi
fi

touch "$RES/CAMPUS25_ALL_DONE"
log "node-a H-queue finished cleanly."
