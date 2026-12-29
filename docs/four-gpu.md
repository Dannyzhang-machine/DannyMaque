# Single-node training on 4 × NVIDIA A100 SXM

[English overview](../README.md) · [中文说明](../README.zh-CN.md) · [Training inputs](training.md) · [Launcher](../scripts/run_4gpu.py)

This guide covers one Linux node with four NVIDIA A100 SXM GPUs (80 GB each), CUDA-enabled PyTorch and NCCL. See [experiment settings](../reproduction/experiment-settings.md) for the software versions and hyperparameter comparisons. The launcher makes no assumption about memory capacity. Tune batch sizes and cache limits to fit the cards.

## Check the allocation

Run these commands once from the repository root, using the Python environment in which you installed the project. The launcher prints its target separately from the detected device names. A dry run prints the resolved command and working directory without touching CUDA, models or output folders.

```bash
python scripts/run_4gpu.py --dry-run league --out runs/league --target 150
python scripts/run_4gpu.py check
```

The hardware check requires four visible GPUs and reports NCCL availability, the CUDA device names, compute capabilities and all 12 directed peer-access checks. It then exercises the same coalesced reduction and broadcast as PPO. Inspect `nvidia-smi topo -m` for the actual interconnect. Peer access alone does not identify the fabric.

The launcher respects the existing [CUDA device order](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-visible-devices). For example, `CUDA_VISIBLE_DEVICES=6,2,4,1` maps those allocated cards in that order to logical devices `0,1,2,3`. If the variable is unset, the launcher selects `0,1,2,3`. It rejects empty, duplicate and wrong-length lists. The ordinary entry points remain available for other GPU counts.

## Prepare the training environment

Follow the [training guide](training.md) for replay archives, the Rank prior, the BC policy, earlier value models and external opponents. Build the ordinary extensions first. The batch build targets [A100 compute capability 8.0](https://developer.nvidia.com/cuda/gpus) with `sm_80`.

```bash
python scripts/setup_engine.py
bash train/scripts/build_libriichi.sh
bash utils/value/scripts/build_rust.sh
python scripts/run_4gpu.py build
```

## Choose the job

Each command launches **one stage**. Relative paths after a stage are resolved in its working directory. Use fresh output folders for a new run. Keep miniature tests separate from production runs.

| Stage | Working directory | GPU work |
|---|---|---|
| `grp`, `vg`, `sv` | `utils/grp` or `utils/value` | Four [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) ranks, one per GPU. Per-rank batch sizes determine global batch size. |
| `bc` | `utils/policy` | Distributes variants over the four GPUs. With the supplied two variants, GPUs 0 and 2 share BC, while 1 and 3 share weighted BC. |
| `rl` | `train` | Four game workers, per-GPU continuation processes when enabled, and four-way PPO. The first GPU owns the optimizer. The second handles online critics when enabled. |
| `league` | `train` | One learner coordinates shared tables, four continuation services and four-way PPO for each policy. |
| `situation`, `finetune` | `utils/vh_v3` | Four-way encoder forward passes. The main trainer also distributes games and continuation work. The primary device gathers features in row order for the heads and loss. |
| `eval` | `train` | One panel evaluation process per GPU. |
| `tournament`, `pool`, `round-robin`, `lines`, `round-150` | Repository root | Partition game batches among four GPUs. Use the checkpoint roster required by each tournament. |

Only the first row uses `torchrun`. The launcher starts those ranks itself. Starting multiple copies of the league or self-play controller would make them compete for the same checkpoints.

### Supervised stages

```bash
python scripts/run_4gpu.py grp --out-dir runs/grp_transformer
python scripts/run_4gpu.py vg --out-dir runs/vg_main
python scripts/run_4gpu.py sv --teacher runs/vg_main/best.pt --out-dir runs/sv_main
python scripts/run_4gpu.py bc --teacher-g ../value/runs/vg_main/best.pt --out-dir runs/bc_b0_g
```

### Single-policy and league training

```bash
python scripts/run_4gpu.py rl --out-dir runs/rl_threshold
python scripts/run_4gpu.py league --out runs/mini --target 1 --mini
python scripts/run_4gpu.py league --out runs/league --target 150
```

Each full league round keeps all 625 ordered assignments and 500 seats per policy. The four workers receive 156, 156, 156 and 157 tables. Branch workers read the frozen round-start snapshots. PPO splits each minibatch into up to four nonempty shards and divides every contribution by the same global effective count. Gradients are summed before clipping and stepping the primary optimizer. Weights are copied back in place to preserve captured inference graph addresses. The number of rollout workers can affect stochastic sampling, so different device counts need not produce byte-identical checkpoints.

### Situation 3.0

The encoder needs the extra ron-point labels. Prepare its isolated build first. Use the five round-35 policies and BC as described in [training inputs](training.md). The data-parallel path runs the encoder in eager mode with BF16 autocast. The original model owns the checkpoint parameters.

```bash
bash utils/vh_v3/deploy.sh
python scripts/run_4gpu.py situation --out runs/v3 --target 80
python scripts/run_4gpu.py finetune --src runs/v3 --ckpt r00080.pt --out runs/ft
```

### Evaluation

```bash
python scripts/run_4gpu.py tournament run --models tournament/five_policies.json --out runs/five --seeds 2
python scripts/run_4gpu.py eval --out runs/panel
python scripts/run_4gpu.py round-150 check
python scripts/run_4gpu.py round-150 main
```

The first command uses the five published policies. The remaining commands require additional checkpoints. For the other schedules, replace `round-150` with `pool`, `round-robin` or `lines`. The GPU arena uses `SPB_GPUS=0,1,2,3` inside the allocation. Set `SPB_THREADS` to control CPU threads per worker. CPU affinity follows the scheduler.

## Verify an installation

Run `python -m pytest -q -rs train/tests/test_four_gpu.py`. The CPU cases check partitioning, incomplete minibatches, accumulation, optimizer steps and Situation root ordering. The CUDA case runs on a host with four visible CUDA devices. No throughput or scaling estimate is implied by the target configuration.
