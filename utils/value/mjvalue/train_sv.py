"""v2 自身视角模型 V_h / Q_h 训练入口（目标为冻结的 V_g，见 mjvalue.selfview）。单卡直接运行，多卡用 torchrun：

    python -m mjvalue.train_sv --config configs/sv_b1.json --teacher runs/vg_main/best.pt
    torchrun --standalone --nproc_per_node=4 -m mjvalue.train_sv --config configs/sv_b1.json --teacher runs/vg_main/best.pt

样本流与 V_g 相同（轨迹模式，每场 2 局 × 2 座位，每条只用一次，附带特权观测）：特权观测只给老师 V_g 算目标、
以及作为猜手牌辅助头的标签，学生模型的输入里没有它。老师每一批实时前向，不预先存盘。

每 eval_every_steps 步在 valid_select 固定子集（以及同样大小的训练牌局子集）上评估，
早停与选模型按 valid 的 kl_v + kl_q（对 V_g / Q_g 的 KL）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from . import DATA_SCHEMA_VERSION
from .autotune import choose_precision
from .data import ValueData
from .model import ValueConfig, ValueModel, count_parameters
from .selfview import (DEFAULT_SV_WEIGHTS, forward_sv, load_teacher, run_sv_eval, summarize_sv_train, sv_loss,
                       teacher_targets)
from .common import atomic_save, load_config, lr_lambda, param_groups, setup_distributed
from .train_vg import GLOB_DIM, eval_subset, make_loader, resolve_auto

DEFAULTS = {
    "model": ValueConfig(arch="b1", ev_layers=4, fuse_gate_init=0.1, glob_dim=GLOB_DIM, grp_prior=True, belief_head=True).to_dict(),
    "train": {
        "kyoku_per_game": 2,
        "seats_per_kyoku": 2,
        "epochs": 4,
        "batch_size": 448,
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
        "patience": 10,  # V_g 用 6 时在学习率退火前就停了
        "log_every": 100,
        "seed": 20261015,
        "precision": "auto",
        "loss_weights": dict(DEFAULT_SV_WEIGHTS),
    },
}


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--teacher", type=Path, default=here / "runs" / "vg_main" / "best.pt", help="冻结的 V_g（best.pt）")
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
    if mcfg.oracle_rows or not (mcfg.grp_prior and mcfg.glob_dim == GLOB_DIM):
        raise SystemExit("train_sv 训练的是自身视角模型：需要 oracle_rows=0、grp_prior=true、glob_dim=10")
    world, rank, device = setup_distributed(args.device)
    is_main = rank == 0
    out_dir = args.out_dir or here / "runs" / (args.config.stem if args.config else "sv_default")
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(tcfg["seed"])
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    use_bf16 = choose_precision(tcfg, device) == "bf16"
    autocast_dtype = torch.bfloat16 if use_bf16 else None

    if not args.teacher.exists():
        raise SystemExit(f"缺少老师模型 {args.teacher}：先完成 V_g 训练（scripts/train_vg_server.sh）")
    teacher = load_teacher(args.teacher, device)
    teacher_sha = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
    tdict = torch.load(args.teacher, map_location="cpu", weights_only=False)
    teacher_info = {"path": str(args.teacher), "sha256": teacher_sha, "step": tdict.get("step"),
                    "valid_end_kl_v": (tdict.get("valid") or {}).get("end_kl_v")}
    del tdict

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
        if ckpt["teacher"]["sha256"] != teacher_sha:
            raise SystemExit(f"{last_path} 是用另一个 V_g 训练的，不能续训：换输出目录或删掉旧目录")
        tcfg, notes, hw = ckpt["train_config"], ckpt["notes"], ckpt.get("hardware")
    else:
        tcfg, notes, hw = resolve_auto(tcfg, world)
    if is_main:
        print("配置：")
        for note in notes:
            print("  -", note, flush=True)
        print(f"  - 老师 V_g：{args.teacher}（step {teacher_info['step']}，valid 局终 KL {teacher_info['valid_end_kl_v']}）")

    ddp_model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else model
    optimizer = torch.optim.AdamW(param_groups(model, tcfg["weight_decay"]), lr=tcfg["lr"], betas=tuple(tcfg["betas"]),
                                  fused=device.type == "cuda")
    batch = int(tcfg["batch_size"])
    kyoku, seats = int(tcfg["kyoku_per_game"]), int(tcfg["seats_per_kyoku"])
    # 学生不看特权观测，但样本流仍要带上：老师的输入、猜手牌的标签
    loader_cfg = ValueConfig(**{**mcfg.to_dict(), "oracle_rows": teacher.cfg.oracle_rows,
                                "arch": "b1" if "b1" in (mcfg.arch, teacher.cfg.arch) else "b0"})

    loader = make_loader(train_index, data.labels, loader_cfg, tcfg, batch=batch,
                         seed=seed + 1000 * rank + (ckpt or {}).get("step", 0), train=True, kyoku=kyoku, seats=seats)
    if ckpt is None:
        probe = [next(loader) for _ in range(20)]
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
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        step, best, bad_evals = ckpt["step"], ckpt["best"], ckpt["bad_evals"]
        if is_main:
            print(f"从 {last_path} 续训：step {step}，best {best:.4f}")
        del ckpt

    meta = {
        "config": config, "resolved_train": tcfg, "notes": notes, "hardware": hw, "world_size": world,
        "parameters": n_params, "arch": mcfg.arch, "teacher": teacher_info, "data_manifest": data.manifest["splits"],
        "labels": data.manifest.get("labels_v2"), "data_schema_version": DATA_SCHEMA_VERSION,
        "train_games": len(train_all), "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "torch": torch.__version__, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "bf16": use_bf16,
    }
    if is_main:
        (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"自身视角模型 V_h（{mcfg.arch}，猜手牌 {'开' if mcfg.belief_head else '关'}）参数量 {n_params:,}  卡数 {world}"
              f"  训练牌局 {len(train_all):,}  每场约 {tcfg['samples_per_game']:.1f} 个样本  每 epoch {steps_per_epoch:,} 步"
              f"  共 {total_steps:,} 步  bf16={use_bf16}", flush=True)

    valid_index = eval_subset(data.split("valid_select"), int(tcfg["eval_games"]), rank, world)
    train_probe_index = eval_subset(train_all, int(tcfg["eval_games"]), rank, world)

    def evaluate(index, eval_seed):
        ld = make_loader(index, data.labels, loader_cfg, tcfg, batch=batch, seed=eval_seed, train=False,
                         kyoku=int(tcfg["eval_kyoku_per_game"]), seats=int(tcfg["eval_seats_per_kyoku"]))
        acc = run_sv_eval(ddp_model, teacher, ld, model.perm_utility_self, autocast_dtype)
        acc.all_reduce()
        return acc.result()

    def checkpoint(valid):
        return {"model": model.state_dict(), "config": mcfg.to_dict(), "train_config": tcfg, "notes": notes,
                "hardware": hw, "step": step, "best": best, "bad_evals": bad_evals, "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "valid": valid, "parameters": n_params, "teacher": teacher_info,
                "labels": data.manifest.get("labels_v2"), "data_schema_version": DATA_SCHEMA_VERSION, "kind": "selfview_vh"}

    weights = tcfg["loss_weights"]
    running = torch.zeros(8, device=device)
    t_log, wait = time.time(), 0.0
    ddp_model.train()
    if bad_evals >= tcfg["patience"]:
        step = total_steps
    while step < total_steps:
        t_wait = time.perf_counter()
        b = pending.pop(0) if pending else next(loader)
        wait += time.perf_counter() - t_wait
        target = teacher_targets(teacher, b, autocast_dtype)
        out = forward_sv(ddp_model, b, autocast_dtype)
        loss, stats = sv_loss(out, b, target, model.perm_utility_self, weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()
        scheduler.step()
        step += 1
        running += stats
        if step % tcfg["log_every"] == 0:
            if world > 1:
                dist.all_reduce(running)
            if is_main:
                s = summarize_sv_train(running)
                dt = time.time() - t_log
                belief = (f"  手牌CE {s['belief_count_ce']:.3f}  听牌 {s['belief_wait_bce']:.3f}"
                          f"  是否听牌 {s['belief_tenpai_bce']:.3f}") if mcfg.belief_head else ""
                print(f"step {step}/{total_steps} ep {step / steps_per_epoch:.2f}  KL(V_g‖V_h) {s['v_kl']:.4f}"
                      f"  KL(Q_g‖Q_h) {s['q_kl']:.4f}  U_mse {s['v_utility_mse']:.4f}{belief}"
                      f"  lr {scheduler.get_last_lr()[0]:.2e}  {s['samples'] / dt:,.0f} 样本/秒  等数据 {wait / dt:.0%}", flush=True)
            running.zero_()
            t_log, wait = time.time(), 0.0
        if step % tcfg["eval_every_steps"] == 0 or step == total_steps:
            valid = evaluate(valid_index, 777)
            train_probe = evaluate(train_probe_index, 777)
            improved = valid["select"] < best - 1e-5
            if improved:
                best, bad_evals = valid["select"], 0
            else:
                bad_evals += 1
            if is_main:
                gap = valid["select"] - train_probe["select"]
                record = {"step": step, "epoch": step / steps_per_epoch, "lr": scheduler.get_last_lr()[0],
                          "stream": loader.stats() | {"failures": loader.stats()["failures"][:5]},
                          "valid": valid, "train_probe": {k: train_probe[k] for k in ("select", "kl_v", "kl_q")},
                          "train_valid_gap": gap,
                          "fuse_gates": {name: float(torch.tanh(p.detach())) for name, p in model.named_parameters() if "gate_" in name}}
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                st, te, bt = valid["student"], valid["teacher"], valid["by_turn"]
                vb = valid.get("belief")
                belief = (f"  手牌逐牌准确率 {vb['count_acc']:.3f}（全猜0 {vb['count_acc_allzero']:.3f}，持有的牌 {vb['count_acc_held']:.3f}）"
                          f"  是否听牌 {vb['tenpai_acc']:.3f}（全猜没听 {1 - vb['tenpai_rate']:.3f}）") if vb else ""
                print(f"== step {step}  valid KL V {valid['kl_v']:.4f} Q {valid['kl_q']:.4f}"
                      f"（巡目 0-5 {bt['turn0-5']['kl_v']:.4f}，12+ {bt['turn12+']['kl_v']:.4f}）"
                      f"  局终KL GRP {st['end_kl_grp']:.4f} / V_h {st['end_kl_v']:.4f} / V_g {te['end_kl_v']:.4f}"
                      f"  信息运气 均值 {valid['info_mean']:+.4f} rms {valid['info_rms']:.4f}{belief}"
                      + (f"  事件注意力门 {' '.join(f'{g:+.3f}' for n, g in record['fuse_gates'].items() if 'attn' in n)}"
                         if record["fuse_gates"] else "")
                      + f"  valid-train {gap:+.4f}{'  !! 过拟合' if gap > 0.02 else ''}"
                      f"  {'*最佳' if improved else ''}", flush=True)
                state = checkpoint(valid)
                if improved:
                    atomic_save({k: state[k] for k in ("model", "config", "train_config", "step", "valid", "parameters",
                                                       "teacher", "labels", "data_schema_version", "kind")}, best_path)
                atomic_save(state, last_path)
            ddp_model.train()
            if bad_evals >= tcfg["patience"]:
                if is_main:
                    print(f"valid_select 连续 {bad_evals} 次评估没有改善，提前停止")
                break
    loader.close()
    if is_main:
        (out_dir / "DONE").write_text(f"step {step}\nbest {best}\n", encoding="utf-8")
        print(f"完成。最佳 valid KL(V)+KL(Q) {best:.4f}，模型在 {best_path}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
