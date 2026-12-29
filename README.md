# DannyMaque

**Four-player Riichi Mahjong AI** · [中文](README.zh-CN.md) · [Seven model checkpoints](https://huggingface.co/Uppermachine/DannyMaque-models) · [Reproduce the results](reproduction/README.md) · [Experiment settings](reproduction/experiment-settings.md)

DannyMaque trains Mahjong policies from human replays and self-play. Five policies play at the same tables but learn from different placement scores. Use the released policies to compare playing styles, run duplicate matches on shared walls, or train a new policy with your own scoring rule.

## Reproduce the tournament results

The round robin compares 39 policies over 1,316,016 simulated matches. Run the following from the repository root to reconstruct the standings and Elo ratings.

~~~bash
python -m pip install -r reproduction/requirements.txt
python reproduction/analysis/tournament.py --bootstrap
~~~

The [reproduction guide](reproduction/README.md) covers the numerical figures and Lean proofs. These checks use saved results and need no game logs, model downloads or GPU. The five v2.1 policies below were trained in a separate league.

## Choose a model

| Policy | Checkpoint | Placement objective |
|---|---|---|
| Defensive | [S3](https://huggingface.co/Uppermachine/DannyMaque-models/blob/main/v2.1/S3.pt) | Strongest penalty for fourth place |
| Cautious | [J3](https://huggingface.co/Uppermachine/DannyMaque-models/blob/main/v2.1/J3.pt) | Moderate penalty for fourth place |
| Balanced | [AVG](https://huggingface.co/Uppermachine/DannyMaque-models/blob/main/v2.1/AVG.pt) | Equal spacing between consecutive places |
| Active | [J3R](https://huggingface.co/Uppermachine/DannyMaque-models/blob/main/v2.1/J3R.pt) | Moderate premium for first place |
| Aggressive | [S3R](https://huggingface.co/Uppermachine/DannyMaque-models/blob/main/v2.1/S3R.pt) | Strongest premium for first place |

Two support models complete the set. **Rank 1.0** predicts the distribution over 24 final placements from round-start scores. **Situation 3.0** uses the player's view to estimate placement, opponent readiness and deal-in risk. See the [checkpoint inventory](models/README.md) for paths, sizes and SHA-256 digests.

## Run a first check

Use Python 3.11 or 3.12 and Git. The checks below need neither Rust nor a GPU. The seven checkpoints are available without signing in.

```bash
git clone https://github.com/Dannyzhang-machine/DannyMaque.git
cd DannyMaque
python -m venv .venv
source .venv/bin/activate  # PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/download_models.py --group latest --verify-sha256
python scripts/check_models.py
```

The check loads all seven models and runs synthetic inputs through each network. For offline verification, use `python scripts/download_models.py --group all --verify-only`.

## Play a duplicate match

On Linux, install Rust 1.85+ and a C/C++ toolchain. The [engine setup](patches/README.md) fetches a pinned revision of [Mortal](https://github.com/Equim-chan/Mortal) and applies the arena patch.

```bash
python scripts/setup_engine.py
bash train/scripts/build_libriichi.sh
bash utils/value/scripts/build_rust.sh
cd train
python -m mjselfplay.evaluate \
  --challenger policy:../models/policy/pool_r150_20261227/AVG.pt \
  --champion policy:../models/policy/pool_r150_20261227/S3.pt \
  --seeds 2 --block 1
```

Each seed rotates the challenger through four seats against three copies of the other policy. Eight games are enough to check the installation. Use a larger sample to compare strength.

## Four-GPU training

The single-node configuration targets **4 × NVIDIA A100 SXM**. It supports distributed pretraining, concurrent self-play, parallel PPO and tournament workers. See [allocation checks and stage commands](docs/four-gpu.md) for the required models and build steps.

```bash
python scripts/run_4gpu.py check
python scripts/run_4gpu.py --dry-run league --out runs/league --target 150
```

## Explore the code

| Task | Entry point |
|---|---|
| Prepare replays and predict placements | [Data](utils/data/README.md) · [Rank predictor](utils/grp/README.md) |
| Train the value and policy networks | [Value models](utils/value/README.md) · [Behavior cloning](utils/policy/README.md) · [Situation 3.0](utils/vh_v3/README.md) |
| Train one policy or a five-policy league | [Self-play](train/README.md) · [Training sequence and inputs](docs/training.md) |
| Run tournaments and compare placements | [Tournament tools](tournament/README.md) · [Round 35 vs. 150](explanation/v22_pool_elo150/README.md) |
| Accelerate rollouts | [Batched Rust and CUDA engine](tournament/sp_batch/README.md) |
| Inspect the experiments | [Experiment index](explanation/README.md) · [Analysis and figure code](reproduction/README.md) · [Lean proofs](theory/README.md) |
| Inspect earlier training variants | [Original training layout](training/README.md) |

The seven inference checkpoints do not contain training trajectories, optimizer state or earlier opponents. [Training inputs](docs/training.md) explains which models to train, obtain separately or retain at intermediate rounds. The research scripts refer to experiment-specific outputs. Raw replays, external weights and run archives are excluded.

## Attribution and licenses

Please credit [Dannyzhang-machine / DannyMaque](https://github.com/Dannyzhang-machine/DannyMaque) when sharing work based on the project. We release our research code and our own experimental data, including simulated match outcomes, under [AGPL-3.0-or-later](LICENSE). The [third-party game archives](reproduction/record_sources.json) remain subject to their providers’ terms. The seven weights on [Hugging Face](https://huggingface.co/Uppermachine/DannyMaque-models) use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Third-party components retain their own licenses. See [CITATION.cff](CITATION.cff) for the software citation.
