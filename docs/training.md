# Training and evaluation

[Project overview](../README.md) · [Model files](https://huggingface.co/Uppermachine/DannyMaque-models) · [Checkpoint hashes](../models/manifest.json)

Use the root-level `train/`, `utils/` and `tournament/` paths for the maintained entry points. Earlier experiments have a separate [training layout](../training/README.md). Run the commands below from the repository root unless a block changes directory.

For **4 × NVIDIA A100 SXM**, use the [four-GPU launcher](four-gpu.md). It handles the process layout for each stage. The commands below remain usable on smaller allocations.

## 1. Build the engines

After installing the [requirements](../requirements.txt), use Linux with Rust 1.85+, a C/C++ compiler and Git. CUDA training and the batch engine require a supported NVIDIA GPU, CUDA-enabled PyTorch and the CUDA toolkit with `nvcc`.

```bash
python scripts/setup_engine.py
bash train/scripts/build_libriichi.sh
bash utils/value/scripts/build_rust.sh
python tournament/sp_batch/build.py
```

The setup script exports a pinned Mortal revision and applies [the patch](../patches/README.md). Keep the default `external/libriichi` location for Cargo. The first two extensions support ordinary paired play and replay encoding. The final build provides the batch arena for the five-policy league.

## 2. Learn the initial models

1. [Replay preparation](../utils/data/README.md) uses `python utils/data/scripts/download_data.py`. Review the upstream data terms and disk requirements first.
2. [GRP](../utils/grp/README.md) learns placements from sequences of round-start scores. The released Rank model can also be used directly.
3. [Value training](../utils/value/README.md) packs games by split, trains the privileged critic and distills a self-view critic. The original single-policy settings use `vg_v2_20261015.pt` and `vh_v2_20261016.pt`.
4. [Behavior cloning](../utils/policy/README.md) learns an initial policy. The unweighted BC checkpoint plays the role of `pi0_bc_20261016.pt`. Keep this checkpoint for KL regularization and Situation training.
5. [Self-play](../train/README.md) starts from BC or a saved policy. Inspect `models` and `league.opponents` in the chosen configuration. Set the paths to the trained checkpoints and [external opponents](../models/baselines/README.md) that you use. If online critic refresh mixes human examples, prepare that cache first with `python -m mjselfplay.human_replay build` from `train/`.

The v2.1 download is an inference release. Earlier teachers, the BC model, raw replay packs, third-party opponents and training state are separate inputs. Snapshot names are labels for the original runs. Fresh training may produce different values.

## 3. Initialize the league

The published [league configuration](../train/configs/league.json) starts all five policies from `it240`. For a new run, set `start` to a compatible policy. The table identifies the historical checkpoints by file name and checksum. They are separate from the seven public v2.1 weights. To initialize a fresh league, train a starting policy following the steps above.

| Earlier asset | Path from the repository root | SHA-256 |
|---|---|---|
| `NiuDaoXiaoShi_v1.pt` | `models/policy/rl_it240_20261124.pt` | `e1143514b8202d5c9e58cc14f82b33e4785be9b901c0438759ea9236589d1c09` |
| `NiuDaoXiaoShi_Saint3_v1.pt` | `models/policy/saint3_it200_20261124.pt` | `ce2f62ac195665b13b701506d7a873629a65b4ade7a0695c5b5e6078ad1dc218` |
| `NiuDaoXiaoShi_Situation_Vh.pt` | `models/value/vh_v2_20261016.pt` | `1f0e2663f75393a0d503ab55f9999d60cecf1d96356117fe545aa66047ebf5f3` |

Run the league with the Rank checkpoint installed. Each of the 625 ordered assignments of five policies to four seats appears once per full round. Each seat is scored by the objective of its policy. The five policies are updated after gathering the batch.

```bash
cd train
python -m mjselfplay.train_league --config configs/league.json --out runs/mini --target 1 --mini
python -m mjselfplay.train_league --config configs/league.json --out runs/league --target 150
```

Use separate output directories for the miniature and full runs. Retain `runs/league/snapshots/<policy>/it00035.pt` and `it00150.pt`. The five v2.1 policies came from round 150.

## 4. Train Situation 3.0

[Situation 3.0](../utils/vh_v3/README.md) starts from the older self-view critic. Its six simulation policies are the **round-35** league and BC. They are different from the round-150 inference set. Point `utils/vh_v3/models/` at those files as `S3.pt`, `J3.pt`, `AVG.pt`, `J3R.pt`, `S3R.pt` and `pi0.pt`, or use the fallback paths in [train.py](../utils/vh_v3/train.py). Prepare the replay data under `utils/value/data` and the GRP split under `utils/grp/data`.

```bash
cd utils/vh_v3
bash deploy.sh
bash run.sh runs/v3 80
python finetune.py --src runs/v3 --ckpt r00080.pt --out runs/ft
```

The deployment script builds a separate encoder with ron-point labels. The distributed checkpoint corresponds to `vh_v3_ft_uncal.pt` after replay fine-tuning.

## 5. Evaluate

For a first paired match, use the [two-policy example](../README.md#play-a-duplicate-match). For a four-way comparison with only the v2.1 policies, use the example roster from the repository root.

```bash
python tournament/dual_tournament.py run --models tournament/five_policies.json --out runs/five --seeds 2
```

This runs all five quartets and all 24 seat permutations per quartet. Two seeds check execution only. For new seed counts, use a fresh output directory. The [historical round-35 vs. round-150 schedule](../explanation/v22_pool_elo150/README.md) uses all ten snapshots plus four reference policies. It requires the earlier `it240`, `saint3`, `rl_v1` and the external M-Deep checkpoint. The older [13-policy tournament](../tournament/pool_elo/README.md) has a different roster.

## Checks

```bash
python -m pytest -q
python explanation/v22_pool_elo150/schedule.py
```

Some tests require native extensions, replay archives, earlier model files or multiple GPUs. Use `python -m pytest -rs` for the reason behind each skip.
