# Experiment settings and hardware

[Reproduction guide](README.md) · [Implementation notes](implementation.md) · [Replay manifest](record_sources.json)

To check the plateau reported in Appendix B.2 (S2.2 in the standalone supplement), run the following from the directory containing this file. It takes only Python's standard library. The [input](monitoring.json) contains the 800 block means recorded at the 20 evaluations.

```bash
python monitoring.py
```

The first ten checkpoints average 2.475725 and the last ten average 2.478350. The difference is **+0.002625 places**, reported as 0.003 worse. These are repeated measurements of one training trajectory. All evaluations use the same 1,000 wall seeds. The per-checkpoint intervals describe evaluation uncertainty and do not measure variation across training runs.

## Hardware used in the study

We used three compute nodes at different stages of the study. Each scoring run used a single GPU. The 39-policy tournament used both RTX 3090 Ti GPUs.

| NVIDIA GPUs (memory per GPU) | Host CPU | Host RAM | CPU L1 data / instruction | L2 | L3 |
| --- | --- | --- | ---: | ---: | ---: |
| GeForce RTX 4080 + RTX 4080 SUPER (16 GB each) | Intel Core i7-12700 | 128 GB DDR4-3200 (4 × 32 GB) | 512 / 512 KiB | 12 MiB | 25 MiB |
| 2 × GeForce RTX 3090 Ti (24 GB each) | Intel Core Ultra 5 245K | 96 GB DDR5-4800 (2 × 48 GB) | 416 / 640 KiB | 26 MiB | 24 MiB |
| 4 × A100 SXM (80 GB each) | 2 × AMD EPYC 7543 | 512 GB DDR4-3200 ECC (16 × 32 GB) | 2 / 2 MiB | 32 MiB | 512 MiB |

Cache figures are totals per node. The Intel figures come from the operating system. The EPYC figures are nominal totals for two [32-core processors](https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7543.html). [Each core has 32 KiB of L1 data cache, 32 KiB of L1 instruction cache and 512 KiB of L2 cache](https://www.spec.org/cpu2017/results/res2021q1/cpu2017-20210301-25098.html). Each socket has 256 MiB of L3.

## Reproduction requirements

| Task | Environment and inputs |
| --- | --- |
| Recompute Table 2, numerical figures and selected comparisons | Saved results, CPU only, Python 3.12.13, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.10.9 and Pillow 12.2.0. Install the [pinned packages](requirements.txt). No checkpoints or human logs are needed. |
| Check proofs | Lean 4.19.0 and Mathlib v4.19.0. See the [proof instructions](README.md). |
| Train or simulate on four GPUs | Use one Linux node with four A100 SXM GPUs, a CUDA-enabled PyTorch build, NCCL, CUDA toolkit with nvcc, Rust, a C/C++ compiler and Git. Target `sm_80` for the batch engine. |

### Running on four A100 GPUs

These commands refer to the full source repository. Use Python 3.11 or later and PyTorch 2.4 or later with CUDA. Install a compatible CUDA-enabled PyTorch build before installing the project dependencies. Run from the repository root inside a four-GPU allocation. The dry run resolves the command without starting training. The hardware check exercises device communication.

```bash
python -m pip install -r requirements.txt
python scripts/run_4gpu.py --dry-run league --out runs/league --target 150
python scripts/run_4gpu.py check
nvidia-smi topo -m
```

Follow `docs/training.md` for the engine, data, external baselines and checkpoint prerequisites, then `docs/four-gpu.md` for the individual stages. Launch the controller once. The supervised distributed stages use one rank per GPU. Keep the global batch size fixed when changing the number of ranks. A change in parallelism can alter the order of stochastic samples. The five-policy league above is a launcher example. The 39-policy tournament uses the distinct roster below.

### Software versions

The A100 node ran Ubuntu 24.04. Its experiment environment used Python 3.13.5, the same version used on the RTX 3090 Ti node.

The table gives the software environments for the eight scoring runs. The archived run metadata records the PyTorch builds. The operating system and other package versions reflect the two nodes at the time of the reproducibility check. CUDA denotes the runtime used by PyTorch. A separately installed toolkit can have a different version.

| Component | RTX 3090 Ti (L−3, L−1, L0, L+1) | RTX 4080 series (L−2, L+2, L+3, L0b) |
| --- | --- | --- |
| Operating system | Ubuntu 24.04.4 LTS | Ubuntu 22.04.5 LTS |
| Python / PyTorch | 3.13.5 / 2.11.0+cu130 | 3.13.2 / 2.6.0+cu124 |
| NVIDIA driver / PyTorch CUDA / NCCL | 580.196.07 / 13.0 / 2.28.9 | 580.196.07 / 12.4 / 2.21.5 |
| NumPy / SciPy / Matplotlib | 2.1.3 / 1.15.3 / 3.10.0 | 2.4.3 / 1.15.2 / 3.10.6 |
| psutil / zstandard / rustc | 5.9.0 / 0.23.0 / 1.94.0 | 7.0.0 / 0.25.0 / 1.94.0 |

## Selection and training settings

We report the comparisons for which settings and outcomes are available. Quantities such as the learning rate, penalty and opponent mix changed together in some runs. Their effects cannot be attributed to any single change. The schedules below do not constitute a full factorial search.

### Human records, prediction and imitation

The five files in the [manifest](record_sources.json) contain 907,602 matches. After score checks, 906,115 matches remained. Within each platform, matches are ordered by date, with ties broken by the first eight bytes of the content digest read as an unsigned big-endian integer. The final 5% form the test set and the preceding 5% form the validation set. Even validation keys select models and odd keys calibrate them. The resulting training, selection, calibration and test counts are 815,503, 22,594, 22,712 and 45,306. See `utils/grp/mjgrp/preprocess.py` in the source repository.

| Stage | Settings and evidence for the choice |
| --- | --- |
| Rank predictor | Three Transformer layers, width 128, four heads, dropout 0.1, BF16, seed 20261012. The batch tuner requires at least 100 updates per epoch and caps the global batch at 8,192 games. It chose 7,936. The rate rule `min(0.003, 0.001 * sqrt(batch / 1024))` gives 0.00278388. Training used 122 warm-up steps, weight decay 0.05 and gradient cap 1. The selection split chose epoch 37 of 40. Temperature fitted on calibration was 1.00628. |
| Privileged critic | Compare TD λ = 0.5, 0.8 and 0.95 for one epoch each. Hand-end KL was 0.27904, 0.27779 and 0.27911. We kept 0.8, the lowest of three close values. The main run used seed 20261014, batch 448, learning rate 0.000374166, 2,000 warm-up steps, weight decay 0.05 and gradient cap 1. Best step 132,000. Six checks without improvement stopped training at 144,000. |
| Player-view critic | Distill the privileged critic using the acting player's observations. Four epochs, best step 226,000. Validation KL for the value head was 0.01240. |
| Imitation | Three epochs per variant on a 256-channel, 24-block network. Two ordinary runs and two weighted variants each played 160,000 matches against M-DQN. Mean places were 2.5101 and 2.5158 for ordinary imitation, 2.5204 for privileged weighting and 2.5457 for player-view weighting. We used the first ordinary run as the starting policy. Weights were capped at 20 with scale set by a running standard deviation of advantage. |
| Open-hand risk weight | Six values (0.5, 0.8, 1.0, 1.3, 1.7, 2.2) were compared at 134 validation disagreements, six shared walls each. Average first within 28 seed blocks, then across blocks. The highest mean utility was 0.0440 at 1.3. See the [full comparison](implementation.md). |

### Match training and monitoring

The initial and retuned runs start from ordinary imitation. Each iteration uses 128 wall seeds, four cyclic seat rotations, two opponent draws, GAE λ = 0.8, normalized advantages, PPO clipping at 0.2, two epochs, minibatches of 512, gradient cap 1 and zero entropy coefficient. The online critics use a learning rate of 0.00003, batch size 448 and target decay 0.999.

| Run | Learning rate / KL toward imitation | Opponent mixture and purpose |
| --- | --- | --- |
| Initial | 0.00001 / 0.05 | Imitation 15%, M-Deep 15%, greedy M-CQL 15%, sampled M-CQL 5%, recent snapshots 35%, self-play 15%. We retained iteration 482 (246,784 matches) as the match-trained policy. The log extends through iteration 1,031. |
| Retuned | 0.00002 / 0.03 | M-Deep 35%, M-CQL 35%, self-play 30%. To test whether progress depended on noisy opponents, opponents played greedily with probability 0.95. Checkpoints 250, 500 and 750 were also evaluated on fresh walls. |

Both runs specify seed 20261014 and wall base 0. The training entry point seeds Python's local random generator and PyTorch with the configured seed. Its NumPy generator starts from the seed plus the restart iteration. For zero-based iteration i and opponent draw j in {0, 1}, the base wall index is `(2*i + j)*64`. For the archived comparison use the initial run, iterations 50 through 1,000 in steps of 50, against three copies of M-DQN.

Each checkpoint in [monitoring.json](monitoring.json) stores 40 mean places from the logged `eval.mortal_582500.blocks` field. Block b, numbered from zero, uses 25 consecutive seeds beginning at `1000000 + 25*b`. Each seed supplies four rotations, giving 100 matches per block and 4,000 per checkpoint. The evaluator uses key `0x6576`. The 95% half-width is 1.96 times the sample standard deviation of the 40 means divided by √40. The evaluator removes temporary replay files after scoring. These block means support the reported comparison, but they cannot recover each game's moves.

### Paired continuations and scoring runs

The candidate moves at a position share eight reshuffled walls to reduce noise in differences. We always include the two most probable moves. We target 95% of positions with second-choice probability at least 0.05 and retain 5% below that threshold. This concentrates the budget on close decisions while retaining a comparison group.

| Training segment | Iterations | Learning rate / KL | Position / continuation caps per iteration |
| --- | ---: | --- | ---: |
| From the match-trained policy | 1–140 | 0.00001 / 0.02 toward that policy | 4,096 / 98,304 |
| Continue to the paired policy | 141–240 | 0.000005 / 0 | 8,192 / 163,840 |
| Eight runs from imitation under seven scoring rules | 200 each | 0.000005 / 0 | 8,192 / 163,840 |

The first segment sampled uniformly within each group and mixed M-DQN, snapshots and self-play in proportions 0.5, 0.2 and 0.3. Later segments weighted close positions by one minus the largest action probability and gave equal weight to M-DQN, M-Deep, snapshots and self-play. The scoring runs used two epochs, minibatches of 512 and four accumulation steps. The continuation time limit increased from 900 to 3,000 seconds. Some early iterations used less than the full budget.

The seven primary runs vary θ from −3 to +3 in unit steps with training and continuation seed 20261217 and wall base 520000000. L0b repeats θ = 0 with seed 20261218 and base 540000000 in the second software environment. Treat the repeat as a check on run-to-run variation. The wall stream and software versions also changed. The full configuration files are in `train/configs/scoring/`.

### Tournament

The eight scoring runs contribute checkpoints at iterations 50, 100, 150 and 200. Three reference policies and four external policies bring the total to 39. The schedule in `explanation/v14_elo/schedule.py` uses Python's random generator with seed 20261222, wall key `0x456C6F44` and seeds 730000000–730329003. Each of 82,251 four-policy combinations occurs four times with distinct relative seat orders and four rotations per wall. This gives 1,316,016 matches. Table 2 uses 200 Poisson bootstrap replicates over whole walls with NumPy's default generator seeded at 1. The [reproduction guide](README.md) gives the command.

The saved outcomes support recomputing the standings without training. Replaying the entire tournament requires the historical checkpoint roster. The seven v2.1 inference weights come from separate runs. We do not have a complete search log, independent fit count or random seed for every auxiliary analysis.
