"""GRP 训练入口。单卡直接运行，多卡用 torchrun（DDP，每卡一个进程）：

    # 单卡
    python -m mjgrp.train --config configs/grp_transformer.json
    # 双卡数据并行
    torchrun --standalone --nproc_per_node=4 -m mjgrp.train --config configs/grp_transformer.json

整个数据集放在每张卡的显存里；每个 epoch 用相同随机种子打乱全部训练半庄，再按 rank 交错切分，
所以各卡看到的数据互不重叠、步数相同。全局批量 = batch_games × 卡数，学习率按配置不随卡数自动放大。

每个 epoch 结束在 valid_select 上评估（各卡分片后 all_reduce）。rank 0 原子写入：
- last.pt   完整断点（模型、优化器、调度器、随机数状态、epoch），用 --resume 续训
- best.pt   valid_select 上 perm_nll 最好的模型
- metrics.jsonl  每个 epoch 一行
验证集连续 patience 个 epoch 没有改善则提前停止。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform as py_platform
import random
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from . import DATA_SCHEMA_VERSION
from .dataset import GRPData
from .autotune import choose_precision, recommend
from .evaluate import boundary_report, evaluate
from .model import GRPConfig, GRPModel, count_parameters, grp_loss

DEFAULTS = {
    "model": GRPConfig().to_dict(),
    "train": {
        "epochs": 40,
        "batch_games": "auto",  # 每张卡每步的半庄数；auto 由 autotune 实测显存后决定
        "lr": "auto",  # auto：1e-3 × sqrt(全局批量/1024)，上限 3e-3
        "global_batch_cap": 8192,  # auto 批量的收敛上限
        "min_steps_per_epoch": 100,
        "mem_fraction": 0.8,  # auto 批量最多使用的显存比例
        "min_lr_ratio": 0.05,
        "warmup_steps": "auto",  # auto：总步数的 3%
        "weight_decay": 0.05,
        "betas": [0.9, 0.98],
        "grad_clip": 1.0,
        "utility_weight": 1.0,
        "score_weight": 1.0,
        "patience": 6,
        "log_every": 100,
        "seed": 20261012,
        "precision": "auto",  # auto | bf16 | fp32
    },
}


def load_config(path: Path | None, overrides: list[str]) -> dict:
    config = json.loads(json.dumps(DEFAULTS))
    if path is not None:
        user = json.loads(path.read_text(encoding="utf-8"))
        for section in ("model", "train"):
            config[section].update(user.get(section, {}))
    for item in overrides:  # 形如 train.lr=5e-4 或 model.d_model=192
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        if name not in config[section]:
            raise SystemExit(f"未知配置项 {key}")
        try:
            config[section][name] = json.loads(value)
        except json.JSONDecodeError:
            config[section][name] = value
    return config


def setup_distributed(device_arg: str):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = device_arg == "cuda" and torch.cuda.is_available()
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    if world > 1:
        backend = "nccl" if use_cuda and dist.is_nccl_available() else "gloo"
        dist.init_process_group(backend, timeout=timedelta(minutes=30))
    return world, rank, device


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.ndim >= 2 and "emb" not in name else no_decay).append(param)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_lambda(total_steps, warmup, min_ratio):
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return fn


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=here / "data" / "grp_v1.npz")
    parser.add_argument("--out-dir", type=Path, default=None, help="默认 runs/<配置文件名>")
    parser.add_argument("--set", nargs="*", default=[], help="覆盖配置，如 train.lr=5e-4 model.n_layers=4")
    parser.add_argument("--score-head", action="store_true", help="启用终局点数残差预测头（10k 点单位）")
    parser.add_argument("--resume", action="store_true", help="从 out-dir/last.pt 续训")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--max-steps", type=int, default=0, help="小样本跑通测试：总步数上限")
    parser.add_argument("--limit-train-games", type=int, default=0, help="小样本跑通测试：只用前 N 个训练半庄")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.set)
    if args.score_head:
        config["model"]["score_head"] = True
    mcfg, tcfg = GRPConfig(**config["model"]), config["train"]
    world, rank, device = setup_distributed(args.device)
    is_main = rank == 0
    out_dir = args.out_dir or here / "runs" / (args.config.stem if args.config else "grp_default")
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    seed = tcfg["seed"]
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = choose_precision(tcfg, device) == "bf16" and (device.type != "cuda" or torch.cuda.is_bf16_supported())
    autocast_dtype = torch.bfloat16 if use_bf16 else None

    data = GRPData(args.data, device)
    if data.max_length() > mcfg.max_len:
        raise SystemExit(f"数据中最长 {data.max_length()} 局，超过 model.max_len={mcfg.max_len}")
    train_idx = data.indices("train")
    if args.limit_train_games:
        train_idx = train_idx[:args.limit_train_games]
    valid_idx = data.indices("valid_select")
    valid_shard = valid_idx[rank::world]

    model = GRPModel(mcfg).to(device)
    n_params = count_parameters(model)
    tuning = recommend(tcfg, model, data, device, world, len(train_idx), autocast_dtype)
    tcfg = tuning["train"]
    if is_main:
        print("自动配置：")
        for note in tuning["notes"]:
            print("  -", note, flush=True)
    ddp_model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else model
    optimizer = torch.optim.AdamW(param_groups(model, tcfg["weight_decay"]), lr=tcfg["lr"], betas=tuple(tcfg["betas"]),
                                  fused=device.type == "cuda")
    global_batch = tcfg["batch_games"] * world
    steps_per_epoch = len(train_idx) // global_batch
    if steps_per_epoch == 0:
        raise SystemExit("训练半庄数少于一个全局批量")
    total_steps = steps_per_epoch * tcfg["epochs"]
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(total_steps, tcfg["warmup_steps"], tcfg["min_lr_ratio"]))

    start_epoch, step, best, bad_epochs = 0, 0, float("inf"), 0
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, step, best, bad_epochs = ckpt["epoch"] + 1, ckpt["step"], ckpt["best"], ckpt["bad_epochs"]
        if is_main:
            print(f"从 {last_path} 续训：epoch {start_epoch}，step {step}，best {best:.4f}")

    data_sha = data.file_sha256() if is_main else None
    meta = {
        "config": config, "resolved_train": tcfg, "autotune": tuning["notes"], "hardware": tuning["hardware"],
        "world_size": world, "global_batch_games": global_batch, "parameters": n_params,
        "data": str(args.data), "data_sha256": data_sha, "data_schema_version": DATA_SCHEMA_VERSION,
        "train_games": len(train_idx), "valid_select_games": len(valid_idx), "steps_per_epoch": steps_per_epoch,
        "torch": torch.__version__, "python": py_platform.python_version(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "bf16": use_bf16,
    }
    if is_main:
        (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"参数量 {n_params:,}（{n_params / 1e6:.2f}M）  卡数 {world}  全局批量 {global_batch} 半庄"
              f"  每 epoch {steps_per_epoch} 步  训练半庄 {len(train_idx):,}  bf16={use_bf16}", flush=True)

    def checkpoint(epoch, valid_metrics):
        return {"model": model.state_dict(), "config": mcfg.to_dict(), "train_config": tcfg, "epoch": epoch,
                "step": step, "best": best, "bad_epochs": bad_epochs, "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "rng": rng_state(), "valid": valid_metrics,
                "temperature": float(model.temperature), "data_sha256": data_sha,
                "data_schema_version": DATA_SCHEMA_VERSION, "parameters": n_params}

    stop = False
    for epoch in range(start_epoch, tcfg["epochs"]):
        generator = torch.Generator().manual_seed(seed * 1000 + epoch)
        order = train_idx[torch.randperm(len(train_idx), generator=generator).to(device)]
        order = order[:steps_per_epoch * global_batch][rank::world]
        ddp_model.train()
        running = torch.zeros(3, device=device)
        t0 = time.time()
        for i in range(steps_per_epoch):
            idx = order[i * tcfg["batch_games"]:(i + 1) * tcfg["batch_games"]]
            x, platform, target, lengths = data.batch(idx)
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                if mcfg.score_head:
                    logits, score_pred = ddp_model(x, platform, with_score=True)
                else:
                    logits, score_pred = ddp_model(x, platform), None
            target_score = data.final_score_10k[idx] if (mcfg.score_head and data.final_score_10k is not None) else None
            loss, stats = grp_loss(logits, target, lengths, model.perm_utility, tcfg["utility_weight"],
                                   score_pred=score_pred, target_score=target_score,
                                   score_weight=float(tcfg.get("score_weight", 1.0)) if mcfg.score_head else 0.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            optimizer.step()
            scheduler.step()
            step += 1
            running += torch.stack([stats["nll_sum"], stats["mse_sum"], stats["games"]])
            if is_main and step % tcfg["log_every"] == 0:
                r = running.tolist()
                print(f"epoch {epoch} step {step}/{total_steps}  train perm_nll {r[0] / r[2]:.4f}  utility_mse {r[1] / r[2]:.4f}"
                      f"  lr {scheduler.get_last_lr()[0]:.2e}  {r[2] * world / (time.time() - t0):,.0f} 半庄/秒", flush=True)
            if args.max_steps and step >= args.max_steps:
                stop = True
                break

        if world > 1:
            dist.all_reduce(running)
        acc = evaluate(ddp_model, data, valid_shard, calibrated=False, autocast_dtype=autocast_dtype)
        acc.all_reduce()
        valid = acc.result()
        r = running.tolist()
        improved = valid["perm_nll"] < best - 1e-5
        if improved:
            best, bad_epochs = valid["perm_nll"], 0
        else:
            bad_epochs += 1
        if is_main:
            record = {"epoch": epoch, "step": step, "train_perm_nll": r[0] / max(r[2], 1), "train_utility_mse": r[1] / max(r[2], 1),
                      "valid_perm_nll": valid["perm_nll"], "valid_rank_nll": valid["rank_nll"], "valid_rank_ece": valid["rank_ece"],
                      "valid_utility_mse": valid["utility_mse"], "valid_by_round": valid["by_round"],
                      "lr": scheduler.get_last_lr()[0], "epoch_seconds": round(time.time() - t0, 1)}
            with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"== epoch {epoch}  valid perm_nll {valid['perm_nll']:.4f}  rank_nll {valid['rank_nll']:.4f}"
                  f"  ECE {valid['rank_ece']:.4f}  utility_mse {valid['utility_mse']:.4f}"
                  f"  南4 {valid['by_round']['south4_all_last']}  {'*最佳' if improved else ''}", flush=True)
            state = checkpoint(epoch, valid)
            if improved:
                atomic_save({k: state[k] for k in ("model", "config", "train_config", "epoch", "step", "valid",
                                                   "temperature", "data_sha256", "data_schema_version", "parameters")},
                            best_path)
            atomic_save(state, last_path)
        if bad_epochs >= tcfg["patience"]:
            if is_main:
                print(f"valid_select 连续 {bad_epochs} 个 epoch 没有改善，提前停止")
            break
        if stop:
            break

    if is_main and best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model"])
        report = boundary_report(model, device)
        (out_dir / "boundary_cases.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"完成。最佳 valid perm_nll {best:.4f}，模型在 {best_path}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
