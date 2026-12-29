"""训练开始时探测 CPU / GPU，自动给出训练参数。

    python -m mjgrp.autotune            # 只打印硬件报告和推荐参数，不训练

配置里写 "auto" 的项由本模块决定（默认配置的 batch_games / lr / warmup_steps / precision 都是 auto）；
写成具体数值则原样使用，自动模块不覆盖。

决策规则：
- 卡数：默认单卡（GRP 很小，多卡通信开销不划算）；用 torchrun 启动几个进程就用几张卡。
- 精度：GPU 支持 bf16 就用 bf16，否则 fp32。
- 每卡批量：先用真实数据中最长的半庄做一次前向+反向，实测每个半庄占多少显存，
  再按“显存总量 × mem_fraction − 已占用（数据集 + 模型）”算出能放下的最大批量。
  然后受两个收敛上限约束，取三者最小值，向下取到 256 的倍数：
    · 全局批量不超过 global_batch_cap（默认 8192 半庄）；
    · 每个 epoch 至少 min_steps_per_epoch（默认 100）步。
  GRP 每个半庄只占几十 KB 显存，24 GB 卡理论上一步能放几十万个半庄；
  但那样一个 epoch 只有几步，模型反而训不好。所以显存不是这里的瓶颈，收敛上限才是。
- 学习率：以 1024 半庄对应 1e-3 为基准，按 sqrt(全局批量 / 1024) 放大，上限 3e-3。
- 预热步数：总步数的 3%，至少 50 步。
- CPU 线程：每个进程分到 CPU 核数 / 卡数。数据已整个放进显存，CPU 只负责调度。
多卡时各卡分别实测，取最小可行批量，保证所有卡用同一套参数。
"""

from __future__ import annotations

import math
import os
import platform
from pathlib import Path

import torch
import torch.distributed as dist

BASE_BATCH, BASE_LR, MAX_LR = 1024, 1e-3, 3e-3


def _ram_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    if platform.system() == "Windows":
        import ctypes  # noqa: PLC0415

        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = Status()
        status.dwLength = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
    return None


def hardware_report() -> dict:
    cpus = os.cpu_count() or 1
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else cpus
    ram = _ram_bytes()
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": prop.name, "memory_gb": round(prop.total_memory / 2**30, 1),
                         "capability": f"{prop.major}.{prop.minor}", "sm_count": prop.multi_processor_count,
                         "bf16": prop.major >= 8})
    return {"cpu_logical": cpus, "cpu_usable": usable, "ram_gb": round(ram / 2**30, 1) if ram else None,
            "platform": platform.platform(), "torch": torch.__version__, "cuda": torch.version.cuda, "gpus": gpus}


def is_auto(value) -> bool:
    return isinstance(value, str) and value.lower() == "auto"


def choose_precision(tcfg: dict, device: torch.device) -> str:
    if not is_auto(tcfg["precision"]):
        return tcfg["precision"]
    if device.type == "cuda":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp32"
    return "fp32"


def probe_bytes_per_game(model, data, device, autocast_dtype, probe_games: int = 256) -> float:
    """用最长的若干个半庄做一次前向+反向，实测每个半庄的峰值显存（字节）。"""
    if device.type != "cuda":
        return 0.0
    from .model import grp_loss  # noqa: PLC0415

    longest = torch.argsort(data.lengths, descending=True)[:probe_games]
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    x, platform_ids, target, lengths = data.batch(longest)
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
        logits = model(x, platform_ids)
    loss, _ = grp_loss(logits, target, lengths, model.perm_utility, 1.0)
    loss.backward()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    model.zero_grad(set_to_none=True)
    del x, logits, loss
    torch.cuda.empty_cache()
    return max(peak - baseline, 1) / len(longest)


def recommend(tcfg: dict, model, data, device, world: int, n_train: int, autocast_dtype) -> dict:
    """返回最终使用的训练参数（已代入 auto 项）和决策说明。"""
    hw = hardware_report()
    tuned = dict(tcfg)
    notes = []
    tuned["precision"] = "bf16" if autocast_dtype is not None else "fp32"

    threads = max(1, hw["cpu_usable"] // max(world, 1))
    torch.set_num_threads(threads)
    notes.append(f"每进程 CPU 线程 {threads}（可用 {hw['cpu_usable']} 核 / {world} 进程）")

    cap_global = int(tcfg.get("global_batch_cap", 8192))
    min_steps = int(tcfg.get("min_steps_per_epoch", 100))
    if is_auto(tcfg["batch_games"]):
        per_game = probe_bytes_per_game(model, data, device, autocast_dtype)
        if device.type == "cuda":
            total = torch.cuda.get_device_properties(device).total_memory
            used = torch.cuda.memory_allocated(device)
            budget = total * float(tcfg.get("mem_fraction", 0.8)) - used
            mem_batch = int(budget // per_game)
            notes.append(f"实测每半庄峰值显存 {per_game / 1024:.1f} KB；显存 {total / 2**30:.1f} GB，"
                         f"数据+模型已占 {used / 2**30:.2f} GB → 显存最多可放 {mem_batch:,} 半庄/卡")
        else:
            mem_batch = 1 << 30
            notes.append("CPU 运行：不按显存限制批量")
        mem_batch_t = torch.tensor([mem_batch], device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(mem_batch_t, op=dist.ReduceOp.MIN)
        mem_batch = int(mem_batch_t.item())
        conv_cap = min(cap_global // world, n_train // (min_steps * world))
        batch = min(mem_batch, conv_cap)
        batch = max(128, batch // 256 * 256 if batch >= 256 else batch)
        tuned["batch_games"] = batch
        limiter = "显存" if mem_batch < conv_cap else f"收敛上限（全局 ≤ {cap_global}、每 epoch ≥ {min_steps} 步）"
        notes.append(f"每卡批量 {batch}，全局 {batch * world}（受{limiter}限制）")
    global_batch = int(tuned["batch_games"]) * world

    if is_auto(tcfg["lr"]):
        tuned["lr"] = min(MAX_LR, BASE_LR * math.sqrt(global_batch / BASE_BATCH))
        notes.append(f"学习率 {tuned['lr']:.2e}（1e-3 × sqrt({global_batch}/1024)，上限 3e-3）")
    steps_per_epoch = max(1, n_train // global_batch)
    if is_auto(tcfg["warmup_steps"]):
        tuned["warmup_steps"] = max(50, int(0.03 * steps_per_epoch * int(tcfg["epochs"])))
        notes.append(f"预热 {tuned['warmup_steps']} 步（总步数的 3%）")
    return {"train": tuned, "hardware": hw, "notes": notes}


def main():
    here = Path(__file__).resolve().parents[1]
    print("硬件探测：")
    hw = hardware_report()
    print(f"  CPU {hw['cpu_usable']}/{hw['cpu_logical']} 核可用，内存 {hw['ram_gb']} GB，{hw['platform']}")
    print(f"  torch {hw['torch']}，CUDA {hw['cuda']}")
    for gpu in hw["gpus"]:
        print(f"  GPU{gpu['index']} {gpu['name']} {gpu['memory_gb']} GB，算力 {gpu['capability']}，bf16={gpu['bf16']}")
    if not hw["gpus"]:
        print("  没有可用 GPU")
        return
    import json  # noqa: PLC0415

    from .dataset import GRPData  # noqa: PLC0415
    from .model import GRPConfig, GRPModel  # noqa: PLC0415
    from .train import DEFAULTS  # noqa: PLC0415

    device = torch.device("cuda:0")
    data_path = here / "data" / "grp_v1.npz"
    if not data_path.exists():
        print(f"缺少 {data_path}，跳过显存实测")
        return
    data = GRPData(data_path, device)
    tcfg = json.loads(json.dumps(DEFAULTS["train"]))
    world = int(os.environ.get("NPROC", "1"))  # 预览主线使用的卡数，默认单卡
    precision = choose_precision(tcfg, device)
    model = GRPModel(GRPConfig(**DEFAULTS["model"])).to(device)
    result = recommend(tcfg, model, data, device, world, int((data.split == 0).sum()),
                       torch.bfloat16 if precision == "bf16" else None)
    print(f"按 {world} 卡推荐：")
    for note in result["notes"]:
        print("  -", note)


if __name__ == "__main__":
    main()
