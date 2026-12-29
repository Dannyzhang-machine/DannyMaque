# Behavior-Cloning Policy (`utils/policy`)

Trains the supervised imitation policy $\pi_0$ (`PolicyModel`, 14,221,825 parameters) used as the initialization and KL reference for self-play RL in [`train/`](../../train/README.md).

## Architecture (`mjpolicy/model.py`)

- **Inputs**: Mortal `libriichi` v4 observation `(1012, 34)` and 46-action legal mask.
- **Backbone (B0)**: 1x1 projection + tile embeddings -> 24 pre-activation suit-grouped residual blocks (width 256, GroupNorm + SiLU + SE) -> 34 per-tile features + global context vector.
- **Action head**: scores each legal action from its tile feature, action embedding, and kan-select stage embedding (zero-initialized output layer; temperature calibrated on `valid_calib`).

## Training Variants

| Variant | Sample Weight | Config |
|---|---|---|
| `bc` | Uniform (`1.0`); selected as $\pi_0$ (`pi0_bc_20261016.pt`) | `configs/bc_b0.json`, `configs/bc_b0_g.json` |
| `awbc_g` | $\min(\exp(A / \beta), 20)$ with $A = U(Q_g) - U(V_g)$ | `configs/bc_b0_g.json` |
| `awbc_gh` | $\min(\exp(A / \beta), 20)$ with $A = U(Q_h) - U(V_h)$ | `configs/bc_b0.json` |

## Usage

Prerequisites: preprocessed replay packs in `utils/value/data/` (`labels_v2.npz`) and the built `mjvalue_rs` extension (`utils/value/README.md`).

```bash
cd utils/policy
python -m unittest discover -s tests
python -m mjpolicy.train_bc --config configs/bc_b0.json --out-dir runs/bc_b0
```

Configuration overrides can be passed via `--set key.subkey=value` (e.g., `--data ../value/data_small --max-steps 30` for a quick smoke test).
