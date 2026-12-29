# Large-Scale Tournament Engine & Evaluation (`tournament/`)

Pillar 2 of DannyMaque: high-throughput frozen-policy multi-model round-robin evaluation, Elo / placement-distribution analysis, and paired duplicate 1v3 benchmarking.

## Layout

- [`sp_batch/`](sp_batch/README.md) — GPU SP-feature + DAG batch arena and multi-worker `Fleet` runner (~5x faster bit-exact frozen evaluation).
- [`round_robin/`](round_robin/README.md) — 39-policy all-4-combinations round-robin tournament (1,316,016 hanchan, 4 cycles × 4 seat rotations), within-line dense checkpoint tournament (`lines/`), and Elo / style / payoff-geometry analysis (`analysis/`).
- [`pool_elo/`](pool_elo/README.md) — 13-policy all-4-combinations round-robin tournament for the 5-rule merged-league pool (`S3`, `J3`, `AVG`, `J3R`, `S3R`) vs. reference policies and external Mortal baselines (`rank.py` computes average rank, Elo, and Mahjong Soul Saint-3 / Expert-3 points with wall-cluster bootstrap SEs).
- [`dual_tournament.py`](dual_tournament.py) — Dual-settlement (symmetric rank utility + Saint-3 ladder points) multi-model championship and paired duplicate `one_vs_three` holdout benchmark using standard `libriichi` + `train/mjselfplay`.

## Prerequisites

1. Build external `libriichi` via `python scripts/setup_engine.py`.
2. (For `sp_batch`, `round_robin`, and `pool_elo`) build the GPU batch extension in `tournament/sp_batch/` (`python tournament/sp_batch/build.py`).
3. Download checkpoints via `python scripts/download_models.py --group all` (and obtain external Mortal baselines listed in `models/baselines/README.md`).
