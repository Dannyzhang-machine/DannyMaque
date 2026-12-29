"""Launch one DannyMaque stage on a single node with four visible GPUs.

The reference target is 4 x NVIDIA A100 SXM. Paths passed after the stage
are relative to the stage directory shown by --dry-run.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
COUNT = 4
LOGICAL = ",".join(map(str, range(COUNT)))
TARGET = "4 x NVIDIA A100 SXM"
DDP = ("-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={COUNT}", "--module")

# Only DistributedDataParallel trainers need a torchrun parent. Other entry
# points own their processes, queues, seeds and checkpoint directories.
STAGES = {
    "build": (".", "tournament/sp_batch/build.py", "--arch", "8.0"),
    "grp": ("utils/grp", *DDP, "mjgrp.train", "--config", "configs/grp_transformer.json"),
    "vg": ("utils/value", *DDP, "mjvalue.train_vg", "--config", "configs/vg_b1.json"),
    "sv": ("utils/value", *DDP, "mjvalue.train_sv", "--config", "configs/sv_b1.json"),
    "bc": ("utils/policy", "-m", "mjpolicy.train_bc", "--data-parallel", "--config", "configs/bc_b0_g.json"),
    "rl": ("train", "-m", "mjselfplay.train_rl", "--all-gpus", "--config", "configs/rl_threshold.json"),
    "league": ("train", "-m", "mjselfplay.train_league", "--parallel-ppo", "--config", "configs/league.json"),
    "situation": ("utils/vh_v3", "train.py", "--data-parallel"),
    "finetune": ("utils/vh_v3", "finetune.py", "--data-parallel"),
    "eval": ("train", "-m", "mjeval.run", "--gpus", LOGICAL, "--config", "configs/eval/default.json"),
    "tournament": (".", "tournament/dual_tournament.py"),
    "pool": (".", "tournament/pool_elo/run.py"),
    "round-robin": (".", "tournament/round_robin/run.py"),
    "lines": (".", "tournament/round_robin/lines/run.py"),
    "round-150": (".", "explanation/v22_pool_elo150/run.py"),
}


def environment(parent):
    env = dict(parent)
    if int(env.get("WORLD_SIZE", "1")) > 1 or "LOCAL_RANK" in env:
        raise ValueError("Run this launcher once per node, outside torchrun.")
    # Never expand an existing scheduler allocation, including an empty one.
    ids = [i.strip() for i in env.get("CUDA_VISIBLE_DEVICES", LOGICAL).split(",")]
    if len(ids) != COUNT or len(set(ids)) != COUNT or any(not i or i == "-1" for i in ids):
        raise ValueError(f"Expected four distinct CUDA_VISIBLE_DEVICES entries, got {ids!r}")
    env.update(CUDA_VISIBLE_DEVICES=",".join(ids), SPB_GPUS=LOGICAL,
               TORCH_CUDA_ARCH_LIST="8.0", MAQUE_ROOT=str(ROOT))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "2")
    return env


def check_devices(cuda):
    n = cuda.device_count()
    if n != COUNT:
        raise RuntimeError(f"Expected {COUNT} visible CUDA devices, found {n}. No job started.")
    for i in range(n):
        print(f"cuda:{i}  {cuda.get_device_name(i)}  SM {cuda.get_device_capability(i)}")
    missing = [(i, j) for i in range(n) for j in range(n)
               if i != j and not cuda.can_device_access_peer(i, j)]
    if missing:
        print(f"Peer access unavailable for {missing}. Transfers may be slower.", file=sys.stderr)
    else:
        print("All 12 directed GPU peer pairs support CUDA peer access.")


def check_collectives():
    """Check the same coalesced reduction and broadcast used in PPO."""
    import torch
    from torch.cuda.comm import broadcast_coalesced, reduce_add_coalesced

    parts = [[torch.full((16,), i + 1.0, device=f"cuda:{i}")] for i in range(COUNT)]
    totals = reduce_add_coalesced(parts, destination=0)
    copies = broadcast_coalesced(totals, list(range(COUNT)))
    for i, (values,) in enumerate(copies):
        if values.device.index != i or not (values == sum(range(1, COUNT + 1))).all():
            raise RuntimeError(f"Gradient transfer check failed on cuda:{i}")
    print("Four-device reduction and broadcast passed.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without probing CUDA or starting a job")
    parser.add_argument("stage", choices=["check", *STAGES])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.stage == "check" and args.args:
        parser.error("check takes no stage options")
    try:
        env = environment(os.environ)
    except ValueError as error:
        parser.error(str(error))
    directory, *command = STAGES.get(args.stage, (".",))
    command = [sys.executable, *command, *args.args]
    if args.stage in ("league", "situation"):
        env.setdefault("MJ_INFERENCE_TRANSFER_DTYPE", "bf16")
        env.setdefault("MJ_GRAPH_FIXED_BATCH", "64")
        env.setdefault("MJ_RESULT_DEVICE_LOCKS", "1")
        env.setdefault("MJ_HAND_ANALYSIS_CACHE", "65536")
    print(f"Target: {TARGET}  CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}  SPB_GPUS={LOGICAL}")
    if args.stage != "check":
        print(f"Working directory: {ROOT / directory}\nCommand: {shlex.join(command)}")
    if args.dry_run:
        return
    os.environ.update(env)
    if args.stage != "build":
        import torch
        try:
            check_devices(torch.cuda)
        except RuntimeError as error:
            parser.error(str(error))
        if args.stage in ("grp", "vg", "sv") and not torch.distributed.is_nccl_available():
            parser.error("The distributed trainers need a CUDA build of PyTorch with NCCL.")
        if args.stage == "check":
            print(f"NCCL available: {torch.distributed.is_nccl_available()}")
            check_collectives()
            return
    sys.stdout.flush()
    os.chdir(ROOT / directory)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
