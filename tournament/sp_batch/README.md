# GPU Batched Single-Player (SP) Feature & Arena Engine (`tournament/sp_batch`)

High-throughput frozen-evaluation engine for unconditional greedy v4 policies and Mortal baselines. It builds an isolated PyO3 extension (`fast.so` / `fast.pyd`) plus CUDA library (`dp3.so` / `dp3.dll`) without modifying the regular training engine or model checkpoints.

## Prerequisites

1. Prepare the external patched `libriichi` crate from repository root:
   ```bash
   python scripts/setup_engine.py
   ```
   (Installs patched `libriichi` into `external/libriichi`, or override via `LIBRIICHI_DIR`.)
2. Rust 2024 toolchain (`cargo`), CUDA toolkit (`nvcc`), and a CUDA-enabled PyTorch installation.

## Building

```bash
cd tournament/sp_batch
python build.py
```

- **CUDA architecture detection**: `build.py` automatically detects visible GPUs via `torch.cuda.get_device_capability()`. Override for cross-compilation or headless build hosts via `TORCH_CUDA_ARCH_LIST` (e.g., `TORCH_CUDA_ARCH_LIST="8.6;8.9+PTX"`) or `--arch`.
- **Custom `libriichi` location**: set `LIBRIICHI_DIR=/path/to/libriichi`.
- **Partial builds**: `python build.py --only rust`, `python build.py --only cuda`, or `python build.py --only src`.

## Python API

### Full-Game Evaluation (`FrozenArena`)

```python
from tournament.sp_batch.arena import FrozenArena

# specs: ["policy:/path/to/it240.pt", "mortal:/path/to/model.pth", ...]
# seats[i]: 4 model indices for East/South/West/North; seeds[i]: (wall, key)
with FrozenArena(specs, gpu=0) as arena:
    for seats, seeds in batches:
        games = arena.play_with_stats(seats, seeds)
```

### Counterfactual Branch Rollouts (`FrozenArena` + `InferenceService`)

```python
with FrozenArena(specs, gpu=0) as arena:
    arena.start_service(workers=4)  # single GPU dispatcher, up to 4 concurrent CPU waves
    cache = arena.prepare_branches(hands, positions)
    actions, log_probs, legal = arena.root_policy(cache)
    results = arena.run_branches(cache, jobs, batch=4096)
```

### Multi-GPU / Multi-Process Fleet (`Fleet`)

```python
from tournament.sp_batch.fleet import Fleet

with Fleet(specs, "runs/eval_out", gpus=[0, 1, 2, 3], per_gpu=1, threads=4) as workers:
    summary = workers.run(batches)
```

By default, workers inherit scheduler CPU affinity. To pin CPUs explicitly, pass one group per worker via `groups` or `--cores`. For the four-card A100 SXM setup, use [the launcher](../../docs/four-gpu.md) to set the logical device list and build for `sm_80`.

## Architecture Overview

- **Rust side** (`shape.rs`, `dag.rs`, `compact.rs`, `pipeline.rs`, `branch.rs`): keeps game rules, legal masks, and yaku scoring in Rust; builds compact per-hand SP DAG packets and queues ready batches per policy model.
- **CUDA side** (`dp.cu`, `sp_features.cu`, `hand_shanten.cuh`): expands compact observations on GPU, evaluates high-shanten ukeire via `encode_sp`, and solves low-shanten DP horizons with FP32 strict arithmetic (`--fmad=false --prec-div=true --ftz=false`).
- **Python side** (`accelerate.py`, `arena.py`, `inference_service.py`, `fleet.py`): manages double-buffered staging slots, CUDA Graph replay, optional request coalescing, and multi-process workers.

## Safe Defaults & Tuning Flags

By default, all settings prioritize bit-exact agreement with the reference CPU `libriichi` encoder across GPU architectures:

| Env Var | Default | Description |
| --- | --- | --- |
| `SPB_SHARED_STREAM` | `1` | Share one CUDA stream per GPU process (`0` enables per-engine streams). |
| `SPB_PRECAST` | `0` | Opt-in BF16 weight precasting for frozen eval weights (`1` to enable). |
| `SPB_POLICY_PACK` | `0` | Opt-in NHWC Tensor Core packing for frozen B0 `SuitConv` (`1` to enable). |
| `SPB_GRAPH_SIZES` | `64` | Comma-separated CUDA Graph bucket sizes for `InferenceService` (e.g. `64,128`). |
| `SPB_CPU` | `0` | Fall back to Rust CPU SP calculation while retaining compact staging (`1`). |
| `SPB_PIPELINE` | `1` | Async double-buffered arena scheduling (`0` for synchronous). |
| `SPB_BRANCH` | `1` | Batched GPU branch pipeline in `KyokuSim` (`0` for legacy synchronous loop). |
| `SPB_COALESCE` | `1` | Coalesce ready requests of the same model in `InferenceService` (`0` to disable). |
| `SPB_PREFETCH` | `1` | Pin and async-upload large packets (`>= 512 KiB`) from CPU producer threads (`0` to disable). |

## Verification

- CPU-only unit tests for the request coalescer & dispatcher:
  ```bash
  python -m unittest tournament/sp_batch/test_inference_service.py
  ```
- Exact feature-matrix verification against reference CPU `libriichi`:
  ```bash
  python tournament/sp_batch/bench.py --gpu 0 --walls 4 --warm 0 --verify --models policy:path1 policy:path2 policy:path3 policy:path4
  ```
