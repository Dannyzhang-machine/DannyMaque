# Intra-Round Value Models (`utils/value`)

While GRP (`utils/grp`) models round-to-round placement value $\Phi$, the value models allocate each round's $\Delta\Phi$ across intra-round decisions in two stages:

| Stage | Model | Observation | Training Target | Released Checkpoint |
|---|---|---|---|---|
| 1 | Global value $V_g$ | Self v4 obs + 51-row privileged obs (all opponents' hands/shanten/tenpai, no wall order or ura-dora) | $\text{TD}(\lambda)$ bootstrapped to next-round GRP (or final rank) | `vg_v2_20261015.pt` (end KL 0.2740 vs GRP 0.3077) |
| 2 | Self-view $V_h / Q_h$ | Self-view v4 obs only (+ auxiliary opponent-hand belief head) | Distilled from frozen $V_g / Q_g$ | `vh_v2_20261016.pt` (end KL 0.2886) |

Both models initialize the critics in [`train/`](../../train/README.md).

## Architecture Configurations

| Config | Architecture | Role |
|---|---|---|
| `configs/vg_b1.json` | B1 (suit-grouped residual Conv1D + 4-layer event Transformer) + privileged 51-row input + round context + GRP log-prior | Global critic $V_g$ |
| `configs/sv_b1.json` | B1 + round context + GRP log-prior + belief head | Self-view $V_h / Q_h$ |
| `configs/sv_b0.json` | B0 (no event Transformer) + belief head | Event-branch ablation |
| `configs/sv_b1_nobelief.json` | B1 without belief head | Belief-head ablation |

Observations follow Mortal's `libriichi` v4 representation `(1012, 34)` and 46-action legal mask (`PlayerState::encode_obs(4, at_kan_select)`), verified sample-for-sample against `GameplayLoader`.

## Build `mjvalue_rs`

`mjvalue_rs` links the patched external `libriichi` checkout at `external/libriichi` (AGPL-3.0-or-later).

1. From the repository root, prepare the patched engine:
   ```bash
   python scripts/setup_engine.py
   ```
2. Build the Rust PyO3 extension (requires Rust >= 1.85, edition 2024):
   - Linux:
     ```bash
     cd utils/value
     python -m pip install -r requirements.txt
     bash scripts/build_rust.sh
     ```
   - Windows (PowerShell):
     ```powershell
     cd utils/value
     powershell -ExecutionPolicy Bypass -File scripts/build_rust.ps1
     ```

## Preprocessing & Training

Generate compressed replay packs and GRP-bootstrapped labels (reusing `utils/grp/data/grp_v1.npz` splits):

```bash
cd utils/value
python -m mjvalue.preprocess --grp-model ../../models/grp/grp_v1_20261013.pt --out data
```

For a small local smoke dataset (e.g. every 400th game):

```bash
python -m mjvalue.preprocess --grp-model ../../models/grp/grp_v1_20261013.pt --stride 400 --out data_small
VALUE_TEST_DATA=data_small python -m unittest discover -s tests
python -m mjvalue.train_vg --config configs/vg_b1.json --data data_small --out-dir runs/_smoke --max-steps 30
```

Full training (single-GPU or `torchrun` DDP):

```bash
# Stage 1: Global value model V_g
python -m mjvalue.train_vg --config configs/vg_b1.json --data data --out-dir runs/vg_main

# Stage 2: Self-view value model V_h / Q_h (distilled from V_g)
python -m mjvalue.train_sv --config configs/sv_b1.json --data data \
    --teacher runs/vg_main/best.pt --out-dir runs/sv_main
```

Use `torchrun --standalone --nproc_per_node=<N> -m mjvalue.train_vg ...` for multi-GPU training.

## Module Layout

- `mjvalue_rs/`: PyO3 Rust multi-threaded replay encoder (`Stream`, `process_game`, `luck_game`, `tokens_for_events`)
- `mjvalue/preprocess.py`: packs games by GRP split and computes `labels_v2.npz`
- `mjvalue/model.py`: B0/B1 backbones, V/Q heads, GRP prior residualization, belief head
- `mjvalue/td.py`, `mjvalue/train_vg.py`: $\text{TD}(\lambda)$ targets, martingale diagnostics, and $V_g$ training
- `mjvalue/selfview.py`, `mjvalue/train_sv.py`: $V_h / Q_h$ distillation and belief evaluation
- `mjvalue/data.py`, `mjvalue/common.py`, `mjvalue/autotune.py`: shared streaming, config, checkpointing, and hardware autotuning utilities

## License

`mjvalue_rs` links `libriichi` (AGPL-3.0-or-later) and is licensed under **AGPL-3.0-or-later** (`mjvalue_rs/Cargo.toml`).
