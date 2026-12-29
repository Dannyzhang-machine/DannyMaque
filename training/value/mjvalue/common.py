"""训练入口共用的小工具：配置读取、分布式初始化、优化器参数分组、学习率调度、原子保存。

V_g（train_vg）、V_h（train_sv）、π₀（training/policy）和自对弈（training/selfplay）共用。
"""

from __future__ import annotations

import json
import math
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def load_config(path: Path | None, overrides: list[str], defaults: dict) -> dict:
    config = json.loads(json.dumps(defaults))
    if path is not None:
        user = json.loads(path.read_text(encoding="utf-8"))
        for section in ("model", "train"):
            for key, value in user.get(section, {}).items():
                if key not in config[section]:
                    raise SystemExit(f"{path} 中有未知配置项 {section}.{key}")
                if key == "loss_weights":
                    config[section][key].update(value)
                else:
                    config[section][key] = value
    for item in overrides:  # 形如 train.lr=5e-4、model.blocks=12、train.loss_weights.dphi=1
        key, value = item.split("=", 1)
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            target = target[part]
        if parts[-1] not in target:
            raise SystemExit(f"未知配置项 {key}")
        try:
            target[parts[-1]] = json.loads(value)
        except json.JSONDecodeError:
            target[parts[-1]] = value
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
        dist.init_process_group("nccl" if use_cuda else "gloo", timeout=timedelta(minutes=60))
    return world, rank, device


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 and "emb" not in name and "tile_pos" not in name else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_lambda(total, warmup, min_ratio):
    def fn(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return fn


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
