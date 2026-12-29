# GRP: Hanchan Placement Predictor (`utils/grp`)

GRP reads the sequence of **round-start score states** (round index, honba, kyotaku, and four player scores) and predicts the 24-permutation distribution over final hanchan placements. It does not observe hands or discards; intra-round state evaluation is handled by `V_g` / `V_h` in [`utils/value`](../value/README.md).

Expected placement utility $\Phi$ is computed from the 24-permutation distribution using `UTILITY_BY_RANK` in `mjgrp/model.py` (default symmetric utility $u = (3, 1, -1, -3) / 3$).

## Model Configurations

| Config | Architecture | Parameters | Role |
|---|---|---:|---|
| `configs/grp_transformer.json` | 3-layer causal Transformer (width 128, 4 heads, RMSNorm + RoPE + SwiGLU) | 612,888 | Mainline (`grp_v1_20261013`: test `perm_nll` 2.4494) |
| `configs/grp_mlp.json` | 3-block MLP (current round only) | 415,896 | Ablation without round history |
| `configs/grp_transformer_wide.json` | 4-layer causal Transformer (width 256, 8 heads) | 3,233,304 | Capacity ablation |

## Data Generation

`data/grp_v1.npz` (~83 MB) is excluded from Git; its schema and SHA-256 checksum are recorded in `data/grp_v1.manifest.json`. After downloading raw archives in [`utils/data`](../data/README.md), regenerate it from `utils/grp/`:

```bash
cd utils/grp
python -m pip install -r requirements.txt
python -m mjgrp.preprocess --raw ../data/pretrain_data/raw --out data/grp_v1.npz --verify-sha256
```

Optional cross-check against locally built `libriichi`:

```bash
python -m mjgrp.preprocess --raw ../data/pretrain_data/raw --out data/grp_v1.npz \
    --crosscheck-libriichi ../../train/mjselfplay
```

Splits are chronological within each platform (Tenhou Houou and Mahjong Soul Throne): 815,503 train, 22,594 `valid_select`, 22,712 `valid_calib`, and 45,306 `test` games (906,115 total).

## Training, Evaluation & Export

```bash
cd utils/grp
python -m unittest discover -s tests
python -m mjgrp.autotune                                                  # preview hardware-aware batch/lr settings
python -m mjgrp.train --config configs/grp_transformer.json --out-dir runs/grp_transformer
python -m mjgrp.evaluate --run runs/grp_transformer --data data/grp_v1.npz
python -m mjgrp.export --run runs/grp_transformer --name grp_v1
```

To reproduce the GRU-based Mortal GRP architecture baseline on the same split:

```bash
python scripts/compare_mortal_grp.py data/grp_v1.npz runs/mortal_grp_baseline_test.json
```

Quick smoke test on a small subset:

```bash
python -m mjgrp.train --config configs/grp_transformer.json --out-dir runs/_smoke \
    --set train.epochs=1 train.batch_games=128 --max-steps 20 --limit-train-games 3000
```

## Inference API

```python
from mjgrp.predict import GRPPredictor

grp = GRPPredictor.load("../../models/grp/grp_v1_20261013.pt")
out = grp.predict_events(mjai_events, platform="majsoul")
phi = out["expected_utility"][-1]
```

## Module Layout

- `mjgrp/extract.py`: MJAI boundary extraction and score-continuity / conservation checks
- `mjgrp/preprocess.py`: parallel archive scanning, deduplication, chronological splitting, manifest generation
- `mjgrp/dataset.py`, `mjgrp/model.py`, `mjgrp/autotune.py`, `mjgrp/train.py`: GPU-resident dataset, causal Transformer/MLP, training loop
- `mjgrp/evaluate.py`, `mjgrp/report.py`, `mjgrp/export.py`, `mjgrp/predict.py`: calibration, stratified evaluation, export, and inference
