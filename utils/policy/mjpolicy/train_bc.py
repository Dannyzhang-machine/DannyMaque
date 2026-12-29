"""π₀ 行为克隆训练入口：一条样本流同时训练多个变体（默认：普通 BC 与实力项加权 BC）。

    python -m mjpolicy.train_bc --config configs/bc_b0.json --teacher ../../models/value/vh_v2_20261016.pt
    python -m mjpolicy.train_bc --config configs/bc_b0.json --set "variants=[{\\"name\\":\\"bc\\",\\"weighting\\":\\"none\\"}]"

为什么一条样本流喂多个模型：v4 观测的编码（CPU）是瓶颈，GPU 大半时间在等数据。两个变体共用一条流，
CPU 成本只花一次；而且两者看到的样本和顺序完全相同，比较时只剩“加不加权”这一个差别。
变体按顺序分到各张卡（两张卡时一卡一个），老师模型放在最后一张卡上。不用 DDP。

样本：每场牌局每个座位用蓄水池随机抽 k_per_seat 个决策点（每个 epoch 重新抽），以场为单位打乱，
经过混合缓冲区后成批。只有一个合法动作的决策点（例如立直后摸切）不参与损失和指标。

每 eval_every_steps 步在 valid_select 固定子集上评估。选模型：普通 BC 看 valid NLL；
加权 BC 默认也看 valid NLL（`select` 可改成 policy_adv）。最后在 valid_calib 上为每个变体拟合温度。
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

from . import import_mjvalue
from .bc import WEIGHTINGS, TEACHER_KIND, AdvantageScale, BCMetrics, bc_weighted_loss, load_teacher, teacher_advantages
from .model import PolicyConfig, PolicyModel, check_batch, count_parameters

import_mjvalue()
from mjvalue.parallel import parallel_forward, variant_devices
from mjvalue import DATA_SCHEMA_VERSION  # noqa: E402
from mjvalue.autotune import choose_precision  # noqa: E402
from mjvalue.data import StreamLoader, ValueData  # noqa: E402
from mjvalue.common import atomic_save, load_config, lr_lambda, param_groups  # noqa: E402
from mjvalue.train_vg import eval_subset, resolve_auto  # noqa: E402

DEFAULTS = {
    "model": PolicyConfig(arch="b0", channels=256, blocks=24).to_dict(),
    "variants": [
        {"name": "bc", "weighting": "none"},
        {"name": "awbc_gh", "weighting": "skill", "beta": "auto", "beta_scale": 1.0, "w_max": 20.0},
    ],
    "train": {
        "k_per_seat": 16,
        "epochs": 3,
        "batch_size": 1024,
        "lr": 5e-4,
        "min_lr_ratio": 0.05,
        "warmup_steps": 2000,
        "weight_decay": 0.05,
        "betas": [0.9, 0.98],
        "grad_clip": 1.0,
        "label_smoothing": 0.0,
        "threads": "auto",
        "buffer_samples": "auto",
        "buffer_cap": 262144,
        "eval_every_steps": 2000,
        "eval_games": 2000,
        "eval_k_per_seat": 8,
        "patience": 10,
        "select": "nll",
        "blunder_threshold": 0.05,
        "log_every": 100,
        "seed": 20261016,
        "precision": "auto",
    },
}


def make_stream(index, labels, tcfg, *, batch, seed, train, k, with_tokens, with_oracle, td):
    return StreamLoader(index, labels, k_per_seat=k, batch_size=batch, threads=int(tcfg["threads"]), seed=seed,
                        train=train, with_tokens=with_tokens, reuse=1,
                        buffer_samples=int(tcfg["buffer_samples"]) if train else batch,
                        with_oracle=with_oracle, trajectory=False, td_labels=td)


def to_device(b: dict, device) -> dict:
    return b if b["obs"].device == device else {k: v.to(device, non_blocking=True) for k, v in b.items()}


def policy_inputs(b: dict, arch: str):
    obs = b["obs"]
    return (obs, b["mask"], b["kan_select"], b.get("tokens"), b.get("n_tokens")) if arch == "b1" else (obs, b["mask"], b["kan_select"])


class Variant:
    def __init__(self, spec: dict, mcfg: PolicyConfig, tcfg: dict, device, out_dir: Path):
        if spec["weighting"] not in WEIGHTINGS:
            raise ValueError(f"未知加权方式 {spec['weighting']}，可选 {WEIGHTINGS}")
        self.spec, self.device, self.name = spec, device, spec["name"]
        self.out_dir = out_dir / self.name
        self.model = PolicyModel(mcfg).to(device)
        self.optimizer = torch.optim.AdamW(param_groups(self.model, tcfg["weight_decay"]), lr=tcfg["lr"],
                                           betas=tuple(tcfg["betas"]), fused=device.type == "cuda")
        self.scale = AdvantageScale(spec.get("beta", "auto"), spec.get("beta_scale", 1.0))
        self.best, self.bad_evals, self.stopped = float("inf"), 0, False
        self.running = torch.zeros(4, device=device)
        self.scheduler = None

    def state(self, step, tcfg, extra) -> dict:
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(), "adv_scale": self.scale.state_dict(), "best": self.best,
                "bad_evals": self.bad_evals, "stopped": self.stopped, "step": step, "spec": self.spec,
                "train_config": tcfg, **extra}

    def load(self, ckpt: dict):
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.scale.load_state_dict(ckpt["adv_scale"])
        self.best, self.bad_evals, self.stopped = ckpt["best"], ckpt["bad_evals"], ckpt["stopped"]


@torch.no_grad()
def evaluate(variants, teacher, loader, autocast_dtype, thr):
    accs = {v.name: BCMetrics(v.device, thr) for v in variants}
    for v in variants:
        v.model.eval()
    try:
        for b in loader:
            t_out = None
            if teacher is not None:
                t_out = teacher_advantages(teacher, to_device(b, next(teacher.parameters()).device), autocast_dtype)
            for v in variants:
                bv = to_device(b, v.device)
                with torch.autocast(v.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    logits = v.model(*policy_inputs(bv, v.model.cfg.arch)).float()
                tv = None if t_out is None else {k: x.to(v.device) for k, x in t_out.items()}
                accs[v.name].update(logits, bv, tv)
    finally:
        loader.close()
        for v in variants:
            v.model.train()
    return {name: a.result() for name, a in accs.items()}


@torch.no_grad()
def fit_temperature(model, loader, device, autocast_dtype) -> float:
    """在 valid_calib 上找使 NLL 最小的温度（网格 + 局部细化）。"""
    logits_all, action_all, keep_all = [], [], []
    model.eval()
    try:
        for b in loader:
            b = to_device(b, device)
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                logits_all.append(model(*policy_inputs(b, model.cfg.arch)).float())
            action_all.append(b["action"])
            keep_all.append(b["mask"].sum(-1) > 1)
    finally:
        loader.close()
        model.train()
    logits, action, keep = torch.cat(logits_all), torch.cat(action_all), torch.cat(keep_all)
    logits, action = logits[keep], action[keep]

    def nll(t):
        return float(-torch.log_softmax(logits / t, -1).gather(1, action[:, None]).mean())

    grid = np.exp(np.linspace(np.log(0.5), np.log(2.0), 31))
    t = min(grid, key=nll)
    for step in (0.02, 0.005):
        t = min((t + d * step for d in range(-5, 6)), key=nll)
    return float(t)


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    value_root = here.parent / "value"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--teacher", type=Path, default=None, help="skill 加权需要 V_h（kind=selfview_vh）")
    parser.add_argument("--teacher-g", type=Path, default=here.parents[1] / "models" / "value" / "vg_v2_20261015.pt",
                        help="skill_g 加权需要 V_g（kind=global_vg）")
    parser.add_argument("--data", type=Path, default=value_root / "data")
    parser.add_argument("--grp-data", type=Path, default=here.parent / "grp" / "data" / "grp_v1.npz")
    parser.add_argument("--out-dir", type=Path, default=None, help="默认 runs/<配置文件名>")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--data-parallel", action="store_true", help="Shard each variant across its share of the GPUs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--max-steps", type=int, default=0, help="小样本跑通测试：总步数上限")
    parser.add_argument("--limit-train-games", type=int, default=0, help="小样本跑通测试：只用前 N 场训练牌局")
    args = parser.parse_args(argv)

    config = load_config(args.config, [], DEFAULTS)
    if args.config is not None:  # load_config 只合并 model / train 两节
        user = json.loads(args.config.read_text(encoding="utf-8"))
        unknown = set(user) - {"model", "train", "variants"}
        if unknown:
            raise SystemExit(f"{args.config} 中有未知配置节 {sorted(unknown)}")
        config["variants"] = user.get("variants", config["variants"])
    config = load_config(None, args.set, config)
    mcfg, tcfg, specs = PolicyConfig(**config["model"]), dict(config["train"]), config["variants"]
    names = [s["name"] for s in specs]
    if len(set(names)) != len(names):
        raise SystemExit(f"变体名重复：{names}")
    out_dir = args.out_dir or here / "runs" / (args.config.stem if args.config else "bc_default")
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(tcfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    n_gpu = torch.cuda.device_count() if use_cuda else 0
    if args.data_parallel and not n_gpu:
        parser.error("--data-parallel requires CUDA")
    devices = [torch.device(f"cuda:{i % n_gpu}") if n_gpu else torch.device("cpu") for i in range(len(specs))]
    groups = variant_devices(n_gpu, len(specs)) if args.data_parallel else [[d.index] for d in devices]
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    use_bf16 = choose_precision(tcfg, devices[0]) == "bf16"
    autocast_dtype = torch.bfloat16 if use_bf16 else None

    # 老师：所有加权变体必须用同一种老师（一条流只算一次）
    kinds = {s["weighting"] for s in specs} - {"none"}
    if len(kinds) > 1:
        raise SystemExit(f"一次训练只能用一种老师，现在是 {sorted(kinds)}：分成两次训练")
    teacher, teacher_info = None, None
    if kinds:
        kind = kinds.pop()
        path = args.teacher if kind == "skill" else args.teacher_g
        if path is None or not path.exists():
            raise SystemExit(f"{kind} 加权需要老师模型：{'--teacher <V_h best.pt>' if kind == 'skill' else '--teacher-g <V_g>'}")
        teacher = load_teacher(path, devices[-1], TEACHER_KIND[kind])
        teacher_info = {"weighting": kind, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    # 没有加权变体时，评估仍可用 V_g 当老师算“抽风率”等诊断指标
    eval_teacher = teacher
    if eval_teacher is None and args.teacher_g and args.teacher_g.exists():
        eval_teacher = load_teacher(args.teacher_g, devices[-1], "global_vg")
    with_tokens = mcfg.arch == "b1" or (eval_teacher is not None and eval_teacher.cfg.arch == "b1")
    with_oracle = eval_teacher is not None and eval_teacher.cfg.oracle_rows > 0
    td = eval_teacher is not None

    data = ValueData(args.data, args.grp_data, devices[0])
    if td and data.labels.grp_logp_all is None:
        raise SystemExit("缺少 labels_v2.npz：老师模型需要 GRP 先验")
    train_all = data.split("train")
    if args.limit_train_games:
        train_all = train_all.subset(np.arange(min(args.limit_train_games, len(train_all))))

    last_path = out_dir / "last.pt"
    ckpt = torch.load(last_path, map_location="cpu", weights_only=False) if args.resume and last_path.exists() else None
    if ckpt is not None:
        if ckpt.get("teacher") != teacher_info:
            raise SystemExit(f"{last_path} 用的老师与这次不同，不能续训：换输出目录")
        tcfg, notes, hw = ckpt["train_config"], ckpt["notes"], ckpt.get("hardware")
    else:
        tcfg, notes, hw = resolve_auto(tcfg, 1)
    print("配置：")
    for note in notes:
        print("  -", note, flush=True)

    variants = [Variant(s, mcfg, tcfg, d, out_dir) for s, d in zip(specs, devices)]
    # Keep the unwrapped models for checkpoint compatibility. Gather logits before
    # computing the variant-specific weighting and normalization over the full batch.
    train_models = {}
    for i, variant in enumerate(variants):
        group = groups[i]
        train_models[variant.name] = (parallel_forward(variant.model, group, autocast_dtype)
                                      if len(group) > 1 else variant.model)
    batch = int(tcfg["batch_size"])
    k = int(tcfg["k_per_seat"])
    loader = make_stream(train_all, data.labels, tcfg, batch=batch, seed=seed + (ckpt or {}).get("step", 0), train=True,
                         k=k, with_tokens=with_tokens, with_oracle=with_oracle, td=td)
    if ckpt is None:
        probe = [next(loader) for _ in range(20)]
        # 每个座位每场约有上百个决策点，远多于 k，所以每场 ≈ 4k 个样本；k=0（全用）时按约 500 估计。
        # （预取线程占着 Rust Stream，这里不能读它的统计。）
        samples_per_game = 4.0 * k if k > 0 else 500.0
        steps_per_epoch = max(1, int(len(train_all) * samples_per_game / batch))
        tcfg["samples_per_game"], tcfg["steps_per_epoch"] = samples_per_game, steps_per_epoch
        pending = probe
    else:
        steps_per_epoch, pending = int(tcfg["steps_per_epoch"]), []
    total_steps = steps_per_epoch * int(tcfg["epochs"])
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warm = min(int(tcfg["warmup_steps"]), max(1, total_steps // 10))
    for v in variants:
        v.scheduler = torch.optim.lr_scheduler.LambdaLR(v.optimizer, lr_lambda(total_steps, warm, tcfg["min_lr_ratio"]))
    step = 0
    if ckpt is not None:
        for v in variants:
            v.load(ckpt["variants"][v.name])
        step = ckpt["step"]
        print(f"从 {last_path} 续训：step {step}")
        del ckpt

    n_params = count_parameters(variants[0].model)
    meta = {"config": config, "resolved_train": tcfg, "notes": notes, "hardware": hw, "parameters": n_params,
            "variants": {v.name: {"spec": v.spec, "device": str(v.device), "gpu_ids": group if use_cuda else []}
                         for v, group in zip(variants, groups)}, "teacher": teacher_info,
            "eval_teacher": None if eval_teacher is None else str(eval_teacher.cfg.to_dict()),
            "data_manifest": data.manifest["splits"], "data_schema_version": DATA_SCHEMA_VERSION,
            "train_games": len(train_all), "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
            "torch": torch.__version__, "bf16": use_bf16,
            "gpus": [torch.cuda.get_device_name(i) for i in range(n_gpu)]}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"π₀（{mcfg.arch}，{mcfg.channels}×{mcfg.blocks}）参数量 {n_params:,}  变体 "
          + "、".join(f"{v.name}[{v.spec['weighting']}]@{v.device}" for v in variants)
          + f"  训练牌局 {len(train_all):,}  每场约 {tcfg['samples_per_game']:.1f} 个样本  每 epoch {steps_per_epoch:,} 步"
          f"  共 {total_steps:,} 步  bf16={use_bf16}", flush=True)

    valid_index = eval_subset(data.split("valid_select"), int(tcfg["eval_games"]), 0, 1)
    thr = float(tcfg["blunder_threshold"])

    def run_eval():
        ld = make_stream(valid_index, data.labels, tcfg, batch=batch, seed=777, train=False,
                         k=int(tcfg["eval_k_per_seat"]), with_tokens=with_tokens, with_oracle=with_oracle, td=td)
        return evaluate([v for v in variants if not v.stopped], eval_teacher, ld, autocast_dtype, thr)

    def save_all():
        state = {"variants": {v.name: v.state(step, tcfg, {}) for v in variants}, "step": step, "train_config": tcfg,
                 "notes": notes, "hardware": hw, "teacher": teacher_info}
        atomic_save(state, last_path)

    t_log, wait = time.time(), 0.0
    teacher_dev = devices[-1]
    adv_running = torch.zeros(3, device=teacher_dev)  # [A 和, A 平方和, 样本数]
    while step < total_steps and not all(v.stopped for v in variants):
        t_wait = time.perf_counter()
        b = pending.pop(0) if pending else next(loader)
        wait += time.perf_counter() - t_wait
        if step == 0:
            check_batch(b)
        adv = None
        if teacher is not None:
            bt = to_device(b, teacher_dev)
            adv = teacher_advantages(teacher, bt, autocast_dtype)["adv"]
            keep_t = bt["mask"].sum(-1) > 1
            a = adv[keep_t].double()
            adv_running += torch.stack([a.sum(), a.pow(2).sum(), torch.tensor(float(a.numel()), device=teacher_dev, dtype=torch.float64)]).float()
        for v in variants:
            if v.stopped:
                continue
            bv = to_device(b, v.device)
            with torch.autocast(v.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                logits = train_models[v.name](*policy_inputs(bv, mcfg.arch)).float()
            a_v, beta = None, 1.0
            if v.spec["weighting"] != "none":
                keep = bv["mask"].sum(-1) > 1
                a_v = adv.to(v.device)
                beta = v.scale.update(a_v, keep)
            loss, stats = bc_weighted_loss(logits, bv, label_smoothing=float(tcfg["label_smoothing"]), adv=a_v,
                                           beta=beta, w_max=float(v.spec.get("w_max", 20.0)))
            v.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v.model.parameters(), tcfg["grad_clip"])
            v.optimizer.step()
            v.scheduler.step()
            v.running += stats
        step += 1
        if step % tcfg["log_every"] == 0:
            dt = time.time() - t_log
            parts = []
            for v in variants:
                s = v.running.tolist()
                n = max(s[3], 1.0)
                ess = (s[1] ** 2 / max(s[2], 1e-9)) / n  # 有效样本比例（加权后）
                parts.append(f"{v.name} NLL {s[0] / n:.4f}" + (f" 有效样本 {ess:.0%} β {v.scale.std or 0:.4f}"
                                                              if v.spec["weighting"] != "none" else ""))
                v.running.zero_()
            adv_txt = ""
            if teacher is not None:
                sa, sq, na = adv_running.tolist()
                adv_txt = f"  A 均值 {sa / max(na, 1):+.4f} 标准差 {max(sq / max(na, 1) - (sa / max(na, 1)) ** 2, 0) ** 0.5:.4f}"
                adv_running.zero_()
            print(f"step {step}/{total_steps} ep {step / steps_per_epoch:.2f}  " + "  |  ".join(parts) + adv_txt
                  + f"  lr {variants[0].scheduler.get_last_lr()[0]:.2e}  {batch * tcfg['log_every'] / dt:,.0f} 样本/秒"
                  f"  等数据 {wait / dt:.0%}", flush=True)
            t_log, wait = time.time(), 0.0
        if step % tcfg["eval_every_steps"] == 0 or step == total_steps:
            results = run_eval()
            record = {"step": step, "epoch": step / steps_per_epoch, "lr": variants[0].scheduler.get_last_lr()[0],
                      "stream": loader.stats() | {"failures": loader.stats()["failures"][:5]}, "valid": results}
            with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            for v in variants:
                if v.name not in results:
                    continue
                r = results[v.name]
                key = r["nll"] if tcfg["select"] == "nll" or "policy_adv" not in r else -r["policy_adv"]
                improved = key < v.best - 1e-5
                if improved:
                    v.best, v.bad_evals = key, 0
                    v.out_dir.mkdir(parents=True, exist_ok=True)
                    atomic_save({"model": v.model.state_dict(), "config": mcfg.to_dict(), "spec": v.spec, "step": step,
                                 "valid": r, "parameters": n_params, "teacher": teacher_info,
                                 "data_schema_version": DATA_SCHEMA_VERSION, "kind": "policy_bc"}, v.out_dir / "best.pt")
                else:
                    v.bad_evals += 1
                    if v.bad_evals >= tcfg["patience"]:
                        v.stopped = True
                bt = r["by_type"]
                diag = (f"  策略A {r['policy_adv']:+.4f} 取最大 {r['greedy_adv']:+.4f} 人类 {r['human_adv']:+.4f}"
                        f"  抽风率 {r['greedy_blunder']:.2%}（人类 {r['human_blunder']:.2%}）") if "policy_adv" in r else ""
                print(f"== step {step} [{v.name}] valid NLL {r['nll']:.4f} 命中 {r['acc']:.3f}"
                      f"（弃牌 {bt['discard']['acc']:.3f}，鸣牌 {bt['call']['acc']:.3f}，立直 {bt['riichi']['acc']:.3f}，"
                      f"和牌 {bt['agari']['acc']:.3f}）{diag}  {'*最佳' if improved else ''}"
                      f"{'  提前停止' if v.stopped else ''}", flush=True)
            save_all()
    loader.close()

    # 温度：每个变体的 best.pt 在 valid_calib 上拟合
    calib_index = eval_subset(data.split("valid_calib"), int(tcfg["eval_games"]), 0, 1)
    for v in variants:
        best_path = v.out_dir / "best.pt"
        if not best_path.exists():
            continue
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        v.model.load_state_dict(best["model"])
        ld = make_stream(calib_index, data.labels, tcfg, batch=batch, seed=778, train=False,
                         k=int(tcfg["eval_k_per_seat"]), with_tokens=mcfg.arch == "b1", with_oracle=False, td=False)
        t = fit_temperature(v.model, ld, v.device, autocast_dtype)
        best["temperature"] = t
        best["model"]["temperature"] = torch.tensor(t)
        atomic_save(best, best_path)
        (v.out_dir / "DONE").write_text(f"step {step}\nbest {v.best}\ntemperature {t}\n", encoding="utf-8")
        print(f"[{v.name}] 完成：best {v.best:.4f}，温度 {t:.3f}，模型在 {best_path}")


if __name__ == "__main__":
    main()
