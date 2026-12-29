"""v2 全局场况模型 V_g 训练入口（TD(λ)，见 mjvalue.td）。单卡直接运行，多卡用 torchrun：

    python -m mjvalue.train_vg --config configs/vg_b1.json
    torchrun --standalone --nproc_per_node=2 -m mjvalue.train_vg --config configs/vg_b1.json

与 v1 的区别（v1 失败原因见 README）：
- 样本流是轨迹模式：每回放一场牌局抽 kyoku_per_game 个局 × seats_per_kyoku 个座位，保留整条轨迹；
  缓冲区以轨迹为单位混合，每条轨迹只用一次（没有样本复用）。每个 epoch 换一批局和座位。
- 目标是 TD(λ) 软标签（局边界用冻结 GRP），不再直接拟合半庄最终名次。
- 目标网络：在线网络的指数滑动平均（target=ema），或直接用在线网络不求导（target=online）。

一个 epoch = 每场训练牌局被回放一次；步数按开头几批实测的“每场样本数”估计。
每 eval_every_steps 步在 valid_select 固定子集（以及同样大小的训练牌局子集，用来看 train/valid 差距）上评估。
早停与选模型按 valid 的 end_kl_v（对局终标签的 KL）。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from . import DATA_SCHEMA_VERSION, import_mjgrp
from .autotune import BYTES_PER_BUFFERED_SAMPLE, choose_precision
from .data import StreamLoader, ValueData
from .model import ValueConfig, ValueModel, count_parameters
from .td import DEFAULT_TD_WEIGHTS, check_layout, forward_td, lambda_targets, run_td_eval, summarize_train, td_loss
from .common import atomic_save, load_config, lr_lambda, param_groups, setup_distributed

import_mjgrp()
from mjgrp.autotune import hardware_report, is_auto  # noqa: E402

ORACLE_ROWS, GLOB_DIM = 51, 10

DEFAULTS = {
    "model": ValueConfig(arch="b1", oracle_rows=ORACLE_ROWS, glob_dim=GLOB_DIM, grp_prior=True).to_dict(),
    "train": {
        "kyoku_per_game": 2,  # 每次回放一场牌局抽几个局
        "seats_per_kyoku": 2,  # 每个被抽中的局抽几个座位
        "lam": 0.8,
        "target": "ema",  # ema | online
        "ema_decay": 0.999,
        "epochs": 6,
        "batch_size": 448,  # 每卡（样本数；整条轨迹不截断，实际批量略有浮动）
        "lr": "auto",
        "min_lr_ratio": 0.05,
        "warmup_steps": 2000,
        "weight_decay": 0.05,
        "betas": [0.9, 0.98],
        "grad_clip": 1.0,
        "threads": "auto",
        "buffer_samples": "auto",
        "buffer_cap": 65536,
        "eval_every_steps": 2000,
        "eval_games": 3000,
        "eval_kyoku_per_game": 2,
        "eval_seats_per_kyoku": 2,
        "patience": 6,
        "log_every": 100,
        "seed": 20261014,
        "precision": "auto",
        "loss_weights": dict(DEFAULT_TD_WEIGHTS),
    },
}


def resolve_auto(tcfg: dict, world: int) -> tuple[dict, list[str], dict]:
    hw = hardware_report()
    t, notes = dict(tcfg), []
    if is_auto(t["threads"]):
        t["threads"] = max(1, hw["cpu_usable"] // max(world, 1) - 1)
    notes.append(f"每进程 Rust 编码线程 {t['threads']}（可用 {hw['cpu_usable']} 核 / {world} 进程）")
    global_batch = int(t["batch_size"]) * world
    if is_auto(t["lr"]):
        t["lr"] = min(1e-3, 4e-4 * math.sqrt(global_batch / 1024))
    notes.append(f"全局批量约 {global_batch}，学习率 {t['lr']:.2e}")
    if is_auto(t["buffer_samples"]):
        ram = (hw["ram_gb"] or 16) * 2**30
        t["buffer_samples"] = int(max(4096, min(int(t["buffer_cap"]), 0.25 * ram / world / BYTES_PER_BUFFERED_SAMPLE)))
    notes.append(f"轨迹混合缓冲区 {t['buffer_samples']:,} 样本/进程（约 {t['buffer_samples'] * BYTES_PER_BUFFERED_SAMPLE / 2**30:.1f} GB）")
    return t, notes, hw


def make_loader(index, labels, mcfg, tcfg, *, batch, seed, train, kyoku, seats):
    return StreamLoader(index, labels, k_per_seat=0, batch_size=batch, threads=int(tcfg["threads"]), seed=seed,
                        train=train, with_tokens=mcfg.arch == "b1", reuse=1,
                        buffer_samples=int(tcfg["buffer_samples"]) if train else batch,
                        with_oracle=mcfg.oracle_rows > 0, trajectory=True, kyoku_per_game=kyoku, seats_per_kyoku=seats)


def eval_subset(index, n: int, rank: int, world: int):
    pick = np.linspace(0, len(index) - 1, num=min(n, len(index))).round().astype(np.int64)
    return index.subset(np.unique(pick)).shard(rank, world)


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=here / "data")
    parser.add_argument("--grp-data", type=Path, default=here.parent / "grp" / "data" / "grp_v1.npz")
    parser.add_argument("--out-dir", type=Path, default=None, help="默认 runs/<配置文件名>")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--max-steps", type=int, default=0, help="小样本跑通测试：总步数上限")
    parser.add_argument("--limit-train-games", type=int, default=0, help="小样本跑通测试：只用前 N 场训练牌局")
    args = parser.parse_args(argv)

    config = load_config(args.config, args.set, DEFAULTS)
    mcfg, tcfg = ValueConfig(**config["model"]), config["train"]
    if not (mcfg.grp_prior and mcfg.oracle_rows == ORACLE_ROWS and mcfg.glob_dim == GLOB_DIM):
        raise SystemExit("train_vg 训练的是全局模型：需要 grp_prior=true、oracle_rows=51、glob_dim=10")
    world, rank, device = setup_distributed(args.device)
    is_main = rank == 0
    out_dir = args.out_dir or here / "runs" / (args.config.stem if args.config else "vg_default")
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(tcfg["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed)
    torch.set_num_threads(2)  # CPU 留给 Rust 编码线程
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    use_bf16 = choose_precision(tcfg, device) == "bf16"
    autocast_dtype = torch.bfloat16 if use_bf16 else None

    data = ValueData(args.data, args.grp_data, device)
    if data.labels.grp_logp_all is None:
        raise SystemExit("缺少 labels_v2.npz：python -m mjvalue.preprocess --grp-model ../../models/grp/grp_v1_20261013.pt --labels-only")
    train_all = data.split("train")
    if args.limit_train_games:
        train_all = train_all.subset(np.arange(min(args.limit_train_games, len(train_all))))
    train_index = train_all.shard(rank, world)

    model = ValueModel(mcfg).to(device)
    n_params = count_parameters(model)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    ckpt = torch.load(last_path, map_location=device, weights_only=False) if args.resume and last_path.exists() else None
    if ckpt is not None:
        tcfg, notes, hw = ckpt["train_config"], ckpt["notes"], ckpt.get("hardware")
    else:
        tcfg, notes, hw = resolve_auto(tcfg, world)
    if is_main:
        print("配置：")
        for note in notes:
            print("  -", note, flush=True)

    target = copy.deepcopy(model).eval() if tcfg["target"] == "ema" else None
    if target is not None:
        for p in target.parameters():
            p.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else model
    optimizer = torch.optim.AdamW(param_groups(model, tcfg["weight_decay"]), lr=tcfg["lr"], betas=tuple(tcfg["betas"]),
                                  fused=device.type == "cuda")
    batch = int(tcfg["batch_size"])
    kyoku, seats, lam = int(tcfg["kyoku_per_game"]), int(tcfg["seats_per_kyoku"]), float(tcfg["lam"])

    loader = make_loader(train_index, data.labels, mcfg, tcfg, batch=batch, seed=seed + 1000 * rank + (ckpt or {}).get("step", 0),
                         train=True, kyoku=kyoku, seats=seats)
    # 用开头几批估计“每场牌局产生多少样本”，据此定义 epoch 的步数
    if ckpt is None:
        first = next(loader)
        check_layout(first)
        probe = [first] + [next(loader) for _ in range(19)]
        per_traj = float(sum(int(b["action"].shape[0]) for b in probe)) / sum(int(b["traj"].max()) + 1 for b in probe)
        samples_per_game = per_traj * kyoku * seats
        if world > 1:
            t = torch.tensor([samples_per_game], device=device)
            dist.all_reduce(t)
            samples_per_game = float(t) / world
        steps_per_epoch = max(1, int(len(train_all) * samples_per_game / (batch * world)))
        tcfg["samples_per_game"] = samples_per_game
        tcfg["steps_per_epoch"] = steps_per_epoch
        pending = probe
    else:
        steps_per_epoch, pending = int(tcfg["steps_per_epoch"]), []
    total_steps = steps_per_epoch * int(tcfg["epochs"])
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(total_steps, min(int(tcfg["warmup_steps"]), max(1, total_steps // 10)), tcfg["min_lr_ratio"]))

    step, best, bad_evals = 0, float("inf"), 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        if target is not None:
            target.load_state_dict(ckpt["target"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        step, best, bad_evals = ckpt["step"], ckpt["best"], ckpt["bad_evals"]
        if is_main:
            print(f"从 {last_path} 续训：step {step}，best {best:.4f}")
        del ckpt

    meta = {
        "config": config, "resolved_train": tcfg, "notes": notes, "hardware": hw, "world_size": world,
        "parameters": n_params, "arch": mcfg.arch, "data_manifest": data.manifest["splits"],
        "labels": data.manifest.get("labels_v2"), "data_schema_version": DATA_SCHEMA_VERSION,
        "train_games": len(train_all), "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "torch": torch.__version__, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "bf16": use_bf16,
    }
    if is_main:
        (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"全局模型 V_g（{mcfg.arch}）参数量 {n_params:,}  卡数 {world}  训练牌局 {len(train_all):,}"
              f"  每场约 {tcfg['samples_per_game']:.1f} 个样本  每 epoch {steps_per_epoch:,} 步  共 {total_steps:,} 步"
              f"  λ={lam} 目标网络={tcfg['target']} bf16={use_bf16}", flush=True)

    valid_index = eval_subset(data.split("valid_select"), int(tcfg["eval_games"]), rank, world)
    train_probe_index = eval_subset(train_all, int(tcfg["eval_games"]), rank, world)

    def evaluate(index, eval_seed):
        ld = make_loader(index, data.labels, mcfg, tcfg, batch=batch, seed=eval_seed, train=False,
                         kyoku=int(tcfg["eval_kyoku_per_game"]), seats=int(tcfg["eval_seats_per_kyoku"]))
        acc = run_td_eval(ddp_model, ld, model.perm_utility_self, autocast_dtype)
        acc.all_reduce()
        return acc.result()

    def checkpoint(valid):
        return {"model": model.state_dict(), "target": target.state_dict() if target is not None else None,
                "config": mcfg.to_dict(), "train_config": tcfg, "notes": notes, "hardware": hw, "step": step,
                "best": best, "bad_evals": bad_evals, "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "valid": valid, "parameters": n_params,
                "labels": data.manifest.get("labels_v2"), "data_schema_version": DATA_SCHEMA_VERSION, "kind": "global_vg"}

    weights = tcfg["loss_weights"]
    running = torch.zeros(6, device=device)
    t_log, wait = time.time(), 0.0
    ddp_model.train()
    if bad_evals >= tcfg["patience"]:
        step = total_steps
    while step < total_steps:
        t_wait = time.perf_counter()
        b = pending.pop(0) if pending else next(loader)
        wait += time.perf_counter() - t_wait
        out = forward_td(ddp_model, b, autocast_dtype)
        with torch.no_grad():
            boot = forward_td(target, b, autocast_dtype)["v_logits"] if target is not None else out["v_logits"].detach()
            y = lambda_targets(torch.softmax(boot.float(), -1), b["end_target"], b["step"], b["traj_len"], lam)
        loss, stats = td_loss(out, b, y, model.perm_utility_self, weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()
        scheduler.step()
        if target is not None:
            with torch.no_grad():
                decay = float(tcfg["ema_decay"])
                for pt, po in zip(target.parameters(), model.parameters()):
                    pt.lerp_(po, 1.0 - decay)
                for bt, bo in zip(target.buffers(), model.buffers()):
                    bt.copy_(bo)
        step += 1
        running += stats
        if step % tcfg["log_every"] == 0:
            if world > 1:
                dist.all_reduce(running)
            if is_main:
                s = summarize_train(running)
                dt = time.time() - t_log
                print(f"step {step}/{total_steps} ep {step / steps_per_epoch:.2f}  V-CE {s['v_ce']:.4f}  V-KL {s['v_kl']:.4f}"
                      f"  Q-CE {s['q_ce']:.4f}  U_mse {s['v_utility_mse']:.4f}  结果 {s['outcome_nll']:.3f}"
                      f"  lr {scheduler.get_last_lr()[0]:.2e}  {s['samples'] / dt:,.0f} 样本/秒  等数据 {wait / dt:.0%}", flush=True)
            running.zero_()
            t_log, wait = time.time(), 0.0
        if step % tcfg["eval_every_steps"] == 0 or step == total_steps:
            valid = evaluate(valid_index, 777)
            train_probe = evaluate(train_probe_index, 777)
            improved = valid["end_kl_v"] < best - 1e-5
            if improved:
                best, bad_evals = valid["end_kl_v"], 0
            else:
                bad_evals += 1
            if is_main:
                gap = valid["end_kl_v"] - train_probe["end_kl_v"]
                record = {"step": step, "epoch": step / steps_per_epoch, "lr": scheduler.get_last_lr()[0],
                          "stream": loader.stats() | {"failures": loader.stats()["failures"][:5]},
                          "valid": valid, "train_probe": {k: train_probe[k] for k in ("end_kl_v", "final_nll_v", "u_mse_v")},
                          "train_valid_gap": gap}
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                bt = valid["by_turn"]
                print(f"== step {step}  valid 局终KL V {valid['end_kl_v']:.4f} / GRP {valid['end_kl_grp']:.4f}"
                      f"（巡目 0-5 {bt['turn0-5']['end_kl_v']:.4f}/{bt['turn0-5']['end_kl_grp']:.4f}，"
                      f"12+ {bt['turn12+']['end_kl_v']:.4f}/{bt['turn12+']['end_kl_grp']:.4f}）"
                      f"  终局NLL {valid['final_nll_v']:.4f}/{valid['final_nll_grp']:.4f}"
                      f"  漂移 {valid['drift_step']:+.4f}/{valid['drift_end']:+.4f}"
                      f"  valid-train {gap:+.4f}{'  !! 过拟合' if gap > 0.02 else ''}"
                      f"  {'*最佳' if improved else ''}", flush=True)
                state = checkpoint(valid)
                if improved:
                    atomic_save({k: state[k] for k in ("model", "config", "train_config", "step", "valid", "parameters",
                                                       "labels", "data_schema_version", "kind")}, best_path)
                atomic_save(state, last_path)
            ddp_model.train()
            if bad_evals >= tcfg["patience"]:
                if is_main:
                    print(f"valid_select 连续 {bad_evals} 次评估没有改善，提前停止")
                break
    loader.close()
    if is_main:
        (out_dir / "DONE").write_text(f"step {step}\nbest {best}\n", encoding="utf-8")
        print(f"完成。最佳 valid 局终 KL {best:.4f}，模型在 {best_path}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
