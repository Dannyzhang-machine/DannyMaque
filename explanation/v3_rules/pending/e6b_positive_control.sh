#!/usr/bin/env bash
# E6b: positive control for the budget-limited challenger (q_br).
# Same trainer, budget and seeds layout as fix_4080 Stage 3 (attack_it240: 30 iters x 64 seeds, branch PPO,
# lr 5e-6), but the learner starts from the WEAK pi0 and attacks 3x Clone_Furo (a call-heavy clone
# fine-tuned from pi0, which it240 beats by +0.0775). If the method has power, q - init must be clearly > 0.
# The earlier attack_furo run started from it240 and found no gain, so it could not show this.
set -euo pipefail
REPO="$HOME/DannyMaque"; cd "$REPO"
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY="${PY:-python3}"
PI0="$REPO/models/policy/pi0_bc_20261016.pt"
S42="$REPO/models/baselines/mortal_s42/s42-inference.pth"
M298K="$REPO/models/baselines/mortal_298k/mortal_298k.pth"
CLONE_FURO="$REPO/explanation/runs/paper_3090/clones/Clone_Furo.pt"
CLONE_MENZEN="$REPO/explanation/runs/paper_3090/clones/Clone_Menzen.pt"
OUT="$REPO/explanation/v3_rules/results/E6b/attack_furo_from_pi0"
mkdir -p "$OUT"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$OUT/../e6b.log"; }

if [[ ! -f "$OUT/training/last.pt" ]]; then
  log "train: init=pi0 target=Clone_Furo, 30 iters"
  "$PY" explanation/adversary.py "policy:$CLONE_FURO" "policy:$PI0" "mortal:$S42" "policy:$CLONE_MENZEN" "$OUT" \
    --background3 "mortal:$M298K" \
    --branch --iters 30 --seeds-per-iter 64 --max-positions 3072 --branch-k 8 \
    --lr 5e-6 --kl-coef 0.0 --accum 2 --seed 1440000000 --train
fi
log "eval: deviation ([p,p,p,p] / [init,p,p,p] / [q,p,p,p]) and generalization (vs S42), 400 seeds each"
"$PY" explanation/tables.py "$OUT/deviation.json" "$OUT/eval_deviation" \
  --start 1441000000 --seeds 400 --devices cuda:0 cuda:1 --workers-per-device 2
"$PY" explanation/matches.py "$OUT/eval_deviation" init "$OUT/deviation_vs_init_stats.json"
"$PY" explanation/matches.py "$OUT/eval_deviation" p "$OUT/deviation_stats.json"
"$PY" explanation/tables.py "$OUT/generalization.json" "$OUT/eval_generalization" \
  --start 1442000000 --seeds 400 --devices cuda:0 cuda:1 --workers-per-device 2
"$PY" explanation/matches.py "$OUT/eval_generalization" init "$OUT/generalization_vs_init_stats.json"
touch "$OUT/DONE"
log "done"
