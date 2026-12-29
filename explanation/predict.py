"""High-capacity SuitConv+ResBlock opponent predictors (L0, L0_bag, L1, L2) and transfer matrix."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common import (
    OBS_CHANNELS,
    apply_obs_mask,
    interval,
    opp_riichi_from_obs,
    read,
    save,
)
from mjvalue.model import ResBlock, ValueConfig


@dataclass
class PredictorConfig:
    level: str = "L1"          # L0 | L0_bag | L1 | L2
    target: str = ""           # non-empty for L2 specialist
    channels: int = 192
    blocks: int = 8
    se_reduction: int = 8
    gn_groups: int = 32
    hidden: int = 384
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


class RiverPredictor(nn.Module):
    """Matched-capacity SuitConv + ResBlock + SE predictor operating directly on libriichi v4 (1012, 34).

    Predicts simultaneously for all 3 opponents (rel seats 1, 2, 3):
    - tenpai [B, 3]
    - waits  [B, 3, 34]
    - ron    [B, 3, 34]
    - any_ron [B, 34]
    """

    def __init__(self, cfg: PredictorConfig):
        super().__init__()
        self.cfg = cfg
        c, h = cfg.channels, cfg.hidden
        gn = min(cfg.gn_groups, c)
        while c % gn != 0:
            gn -= 1
        vcfg = ValueConfig(
            arch="b0",
            channels=c,
            blocks=cfg.blocks,
            se_reduction=min(cfg.se_reduction, max(1, c // 4)),
            gn_groups=gn,
            hidden=h,
            dropout=cfg.dropout,
        )
        self.stem = nn.Conv1d(OBS_CHANNELS, c, 1)
        self.tile_pos = nn.Parameter(torch.zeros(c, 34))
        self.blocks = nn.ModuleList(ResBlock(vcfg) for _ in range(cfg.blocks))
        self.trunk_norm = nn.GroupNorm(gn, c)
        self.global_proj = nn.Sequential(
            nn.Linear(2 * c, h),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(h, h),
            nn.SiLU(),
        )
        self.tenpai_head = nn.Linear(h, 3)
        self.wait_head = nn.Sequential(nn.Conv1d(c, c, 1), nn.SiLU(), nn.Conv1d(c, 3, 1))
        self.ron_head = nn.Sequential(nn.Conv1d(c, c, 1), nn.SiLU(), nn.Conv1d(c, 3, 1))
        self.any_ron_head = nn.Sequential(nn.Conv1d(c, c, 1), nn.SiLU(), nn.Conv1d(c, 1, 1))

    def freeze_trunk(self):
        for mod in (self.stem, self.blocks, self.trunk_norm, self.global_proj):
            for p in mod.parameters():
                p.requires_grad_(False)
        self.tile_pos.requires_grad_(False)

    def forward(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
        x = apply_obs_mask(obs.float(), self.cfg.level)
        x = self.stem(x) + self.tile_pos
        for blk in self.blocks:
            x = blk(x)
        x = F.silu(self.trunk_norm(x))
        g = self.global_proj(torch.cat([x.mean(-1), x.amax(-1)], dim=-1))
        return dict(
            tenpai=self.tenpai_head(g),          # [B, 3]
            waits=self.wait_head(x),             # [B, 3, 34]
            ron=self.ron_head(x),                # [B, 3, 34]
            any_ron=self.any_ron_head(x).squeeze(1),  # [B, 34]
        )

    @torch.inference_mode()
    def predict_probs(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self(obs)
        ron = torch.sigmoid(out["ron"].float())
        joint_any = 1.0 - torch.prod(1.0 - ron, dim=1)
        return dict(
            tenpai=torch.sigmoid(out["tenpai"].float()),
            waits=torch.sigmoid(out["waits"].float()),
            ron=ron,
            any_ron=torch.sigmoid(out["any_ron"].float()),
            any_ron_product=joint_any,
        )


def save_checkpoint(path: Path, model: RiverPredictor, extra: dict | None = None):
    payload = dict(config=model.cfg.to_dict(), weights=model.state_dict())
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_predictor(path: Path | str, device: str | torch.device) -> tuple[RiverPredictor, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = PredictorConfig(**ck["config"])
    model = RiverPredictor(cfg).to(device)
    model.load_state_dict(ck["weights"])
    return model.eval(), ck


def _filter_entries(folder: Path, subset: str, holdout: set[str], target: str = "", max_games: int = 0):
    entries = [
        r for r in read(folder / "index.json")
        if r["split"] == subset
        and (subset not in ("train", "valid") or not holdout.intersection(r.get("seats", ())))
        and (not target or target in r.get("seats", ()))
    ]
    if max_games and subset == "train":
        entries = entries[:max_games]
    return entries


def iter_batches(folder: Path, subset: str, *, holdout: set[str], target: str, seed: int, batch: int,
                 max_games: int = 0):
    entries = _filter_entries(folder, subset, holdout, target=target, max_games=max_games)
    rng = np.random.default_rng(seed)
    for j in rng.permutation(len(entries)):
        entry = entries[j]
        with np.load(folder / entry["file"]) as d:
            opps = d["opponents"]
            if target:
                opp_mask = opps == target
                keep = np.flatnonzero(opp_mask.any(axis=1))
            else:
                opp_mask = np.ones((len(opps), 3), dtype=bool)
                keep = np.arange(len(opps))
            if not len(keep):
                continue
            rng.shuffle(keep)
            obs = d["obs"]
            tenpai, waits, ron, any_ron = d["tenpai"], d["waits"], d["ron"], d["any_ron"]
            legal, genbutsu = d["legal"], d["genbutsu"]
            for start in range(0, len(keep), batch):
                idx = keep[start : start + batch]
                yield dict(
                    obs=obs[idx],
                    tenpai=tenpai[idx],
                    waits=waits[idx],
                    ron=ron[idx],
                    any_ron=any_ron[idx],
                    legal=legal[idx],
                    genbutsu=genbutsu[idx],
                    opp_mask=opp_mask[idx],
                    opponents=opps[idx],
                    block=entry["block"],
                )


def _binary_kl_from_logits(logits: torch.Tensor, ref_logits: torch.Tensor) -> torch.Tensor:
    """Elementwise Bernoulli KL(sigmoid(logits) || sigmoid(ref_logits))."""
    z = logits.float()
    zr = ref_logits.detach().float()
    p = torch.sigmoid(z)
    return p * (F.logsigmoid(z) - F.logsigmoid(zr)) + (1.0 - p) * (F.logsigmoid(-z) - F.logsigmoid(-zr))


def _compute_loss(
    out: dict[str, torch.Tensor],
    b: dict[str, torch.Tensor],
    *,
    ref_out: dict[str, torch.Tensor] | None = None,
    kl_coef: float = 0.0,
):
    opp_m = b["opp_mask"].float()  # [B, 3]
    legal = b["legal"].float()     # [B, 34]
    ron_m = opp_m[:, :, None] * legal[:, None, :]  # [B, 3, 34]
    wait_m = opp_m[:, :, None].expand_as(out["waits"])

    l_tenpai = (F.binary_cross_entropy_with_logits(out["tenpai"].float(), b["tenpai"], reduction="none") * opp_m).sum()
    l_wait = (F.binary_cross_entropy_with_logits(out["waits"].float(), b["waits"], reduction="none") * wait_m).sum()
    l_ron = (F.binary_cross_entropy_with_logits(out["ron"].float(), b["ron"], reduction="none") * ron_m).sum()
    l_any = (F.binary_cross_entropy_with_logits(out["any_ron"].float(), b["any_ron"], reduction="none") * legal).sum()

    n_tenpai = opp_m.sum().clamp(min=1.0)
    n_wait = wait_m.sum().clamp(min=1.0)
    n_ron = ron_m.sum().clamp(min=1.0)
    n_any = legal.sum().clamp(min=1.0)

    loss = (l_tenpai / n_tenpai) + (l_wait / n_wait) + 2.0 * (l_ron / n_ron) + 1.5 * (l_any / n_any)
    kl_val = 0.0
    if ref_out is not None and kl_coef > 0.0:
        kl_tp = (_binary_kl_from_logits(out["tenpai"], ref_out["tenpai"]) * opp_m).sum() / n_tenpai
        kl_wt = (_binary_kl_from_logits(out["waits"], ref_out["waits"]) * wait_m).sum() / n_wait
        kl_rn = (_binary_kl_from_logits(out["ron"], ref_out["ron"]) * ron_m).sum() / n_ron
        kl_an = (_binary_kl_from_logits(out["any_ron"], ref_out["any_ron"]) * legal).sum() / n_any
        kl_tot = kl_tp + kl_wt + 2.0 * kl_rn + 1.5 * kl_an
        loss = loss + float(kl_coef) * kl_tot
        kl_val = float(kl_tot.item())
    return loss, float(l_ron.item()), float(ron_m.sum().item()), float(l_tenpai.item()), float(opp_m.sum().item()), kl_val


def _eval_split(
    model: RiverPredictor,
    folder: Path,
    subset: str,
    *,
    holdout: set[str],
    target: str,
    seed: int,
    batch: int,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    tot_loss = tot_ron_nll = tot_ron_n = tot_tp_nll = tot_tp_n = 0.0
    steps = 0
    with torch.no_grad():
        for raw in iter_batches(folder, subset, holdout=holdout, target=target, seed=seed, batch=batch):
            b = {
                k: torch.as_tensor(raw[k], device=device, dtype=torch.float32 if k != "opp_mask" else torch.bool)
                for k in ("obs", "tenpai", "waits", "ron", "any_ron", "legal", "opp_mask")
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(b["obs"])
                loss, rn, rc, tn, tc, _ = _compute_loss(out, b)
            tot_loss += float(loss.item())
            tot_ron_nll += rn
            tot_ron_n += rc
            tot_tp_nll += tn
            tot_tp_n += tc
            steps += 1
    if steps == 0:
        raise ValueError(f"Empty {subset} split (target={target!r})")
    return dict(
        loss=tot_loss / steps,
        ron_nll=tot_ron_nll / max(tot_ron_n, 1.0),
        tenpai_nll=tot_tp_nll / max(tot_tp_n, 1.0),
    )


def _train_one(name: str, cfg: PredictorConfig, args, init_from: Path | None = None):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = RiverPredictor(cfg).to(device)
    ref_model: RiverPredictor | None = None
    if init_from is not None:
        base, _ = load_predictor(init_from, device)
        model.load_state_dict(base.state_dict())
        if cfg.level == "L2" and args.kl_coef > 0.0:
            ref_model = base.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
    if cfg.level == "L2" and args.adapter_only:
        model.freeze_trunk()

    lr = args.specialist_lr if cfg.level == "L2" else args.lr
    epochs = args.specialist_epochs if cfg.level == "L2" else args.epochs
    if cfg.level == "L2" and not args.adapter_only and args.trunk_lr_scale < 1.0:
        trunk_mods = (model.stem, model.blocks, model.trunk_norm, model.global_proj)
        trunk_ids = {id(p) for m in trunk_mods for p in m.parameters()}
        trunk_ids.add(id(model.tile_pos))
        trunk_params = [p for p in model.parameters() if p.requires_grad and id(p) in trunk_ids]
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in trunk_ids]
        opt = torch.optim.AdamW(
            [
                {"params": trunk_params, "lr": lr * float(args.trunk_lr_scale)},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=args.weight_decay,
        )
        params = trunk_params + head_params
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    holdout = set(args.holdout)

    best_val = float("inf")
    history = []
    out_path = args.out / f"{name}.pt"

    # Anchor L2 validation selection at epoch 0 (exact L1 baseline) so small-sample
    # fine-tuning can never degrade validation NLL below L1 due to overfitting.
    if cfg.level == "L2" and init_from is not None:
        val0 = _eval_split(
            model, args.data, "valid", holdout=holdout, target=cfg.target,
            seed=args.seed, batch=args.batch, device=device, use_amp=use_amp,
        )
        best_val = val0["loss"]
        history.append(dict(
            epoch=0,
            valid_loss=val0["loss"],
            valid_ron_nll=val0["ron_nll"],
            valid_tenpai_nll=val0["tenpai_nll"],
        ))
        save_checkpoint(out_path, model, extra=dict(name=name, best_valid_loss=best_val, best_epoch=0, history=history))

    kl_coef = float(args.kl_coef) if cfg.level == "L2" else 0.0
    for epoch in range(epochs):
        ep_log = dict(epoch=epoch + 1)
        model.train(True)
        tot_loss = tot_ron_nll = tot_ron_n = tot_tp_nll = tot_tp_n = tot_kl = 0.0
        steps = 0
        for raw in iter_batches(
            args.data,
            "train",
            holdout=holdout,
            target=cfg.target,
            seed=args.seed + epoch,
            batch=args.batch,
            max_games=args.max_train_games if cfg.level == "L2" else 0,
        ):
            b = {
                k: torch.as_tensor(raw[k], device=device, dtype=torch.float32 if k != "opp_mask" else torch.bool)
                for k in ("obs", "tenpai", "waits", "ron", "any_ron", "legal", "opp_mask")
            }
            ref_out = None
            if ref_model is not None and kl_coef > 0.0:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    ref_out = ref_model(b["obs"])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(b["obs"])
                loss, rn, rc, tn, tc, kl_v = _compute_loss(out, b, ref_out=ref_out, kl_coef=kl_coef)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot_loss += float(loss.item())
            tot_ron_nll += rn
            tot_ron_n += rc
            tot_tp_nll += tn
            tot_tp_n += tc
            tot_kl += kl_v
            steps += 1
        if steps == 0:
            raise ValueError(f"Empty train split for {name} (target={cfg.target!r})")
        ep_log["train_loss"] = tot_loss / steps
        ep_log["train_ron_nll"] = tot_ron_nll / max(tot_ron_n, 1.0)
        ep_log["train_tenpai_nll"] = tot_tp_nll / max(tot_tp_n, 1.0)
        if kl_coef > 0.0:
            ep_log["train_kl_to_L1"] = tot_kl / steps

        val = _eval_split(
            model, args.data, "valid", holdout=holdout, target=cfg.target,
            seed=args.seed + epoch, batch=args.batch, device=device, use_amp=use_amp,
        )
        ep_log["valid_loss"] = val["loss"]
        ep_log["valid_ron_nll"] = val["ron_nll"]
        ep_log["valid_tenpai_nll"] = val["tenpai_nll"]

        sched.step()
        history.append(ep_log)
        if ep_log["valid_loss"] < best_val:
            best_val = ep_log["valid_loss"]
            save_checkpoint(
                out_path, model,
                extra=dict(name=name, best_valid_loss=best_val, best_epoch=epoch + 1, history=history),
            )
    return out_path, history


def fit(args):
    holdout = set(args.holdout)
    for sp in args.specialists:
        if sp in holdout:
            raise ValueError(f"Specialist target {sp} cannot be in --holdout")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}

    for lvl in args.levels:
        cfg = PredictorConfig(
            level=lvl, target="", channels=args.channels, blocks=args.blocks,
            hidden=args.channels * 2, dropout=args.dropout,
        )
        path, hist = _train_one(lvl, cfg, args)
        summary[lvl] = dict(checkpoint=path.name, best_valid_loss=min(h["valid_loss"] for h in hist), epochs=len(hist))

    l1_path = args.out / "L1.pt"
    for target in args.specialists:
        if not l1_path.is_file():
            raise FileNotFoundError(f"L1 checkpoint required before specialist adaptation: {l1_path}")
        name = f"L2_{target}"
        cfg = PredictorConfig(
            level="L2", target=target, channels=args.channels, blocks=args.blocks,
            hidden=args.channels * 2, dropout=args.dropout,
        )
        path, hist = _train_one(name, cfg, args, init_from=l1_path)
        best_h = min(hist, key=lambda h: h["valid_loss"])
        summary[name] = dict(
            checkpoint=path.name,
            target=target,
            adapter_only=args.adapter_only,
            kl_coef=args.kl_coef,
            trunk_lr_scale=args.trunk_lr_scale,
            best_valid_loss=best_h["valid_loss"],
            best_epoch=best_h["epoch"],
            l1_valid_loss=hist[0]["valid_loss"],
            epochs=len(hist) - 1,
        )
    save(args.out / "train_summary.json", summary)


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = int(y_true.sum())
    if pos == 0 or pos == len(y_true):
        return None
    order = np.argsort(-y_score, kind="mergesort")
    tp = np.cumsum(y_true[order])
    prec = tp / np.arange(1, len(y_true) + 1)
    return float(prec[y_true[order] > 0].mean())


@torch.inference_mode()
def assess(args):
    device = torch.device(args.device)
    ck_paths = sorted(args.models.glob("*.pt"))
    if not ck_paths:
        raise FileNotFoundError(f"No checkpoints found in {args.models}")
    models: dict[str, RiverPredictor] = {}
    for p in ck_paths:
        m, _ = load_predictor(p, device)
        models[p.stem] = m
    if "L1" not in models:
        raise ValueError("assess requires L1.pt as universal reference")

    sources = [(args.data, "test")]
    if args.human:
        gen_ids = {r["file"] for r in read(args.data / "index.json")}
        hum_ids = {r["file"] for r in read(args.human / "index.json")}
        if gen_ids.intersection(hum_ids):
            raise ValueError("Human evaluation set overlaps generated dataset")
        sources.append((args.human, "human"))

    # Accumulators: stats[(subset, group, task, model)] -> bins [10, 6]: (n, sum_p, sum_y, sum_ll, sum_br, sum_tv)
    stats = defaultdict(lambda: np.zeros((10, 6), dtype=np.float64))
    blocks = defaultdict(lambda: np.zeros(4, dtype=np.float64))
    score_buf = defaultdict(lambda: ([], []))  # capped sample buffer for AUPRC
    MAX_AUPRC_SAMPLES = 200_000

    for folder, subset in sources:
        for raw in iter_batches(folder, subset, holdout=set(), target="", seed=0, batch=args.batch):
            obs_t = torch.as_tensor(raw["obs"], device=device, dtype=torch.float32)
            preds = {name: {k: v.cpu().numpy() for k, v in m.predict_probs(obs_t).items()} for name, m in models.items()}
            opps = raw["opponents"]              # [B, 3]
            legal = raw["legal"]                 # [B, 34]
            gb = raw["genbutsu"]                 # [B, 3, 34]
            opp_ri = opp_riichi_from_obs(raw["obs"])  # [B, 3]
            block = raw["block"]

            for group in np.unique(opps):
                gm = opps == group  # [B, 3]
                task_specs = [
                    ("tenpai", raw["tenpai"], gm, "tenpai"),
                    ("wait", raw["waits"], gm[:, :, None] & np.ones((1, 1, 34), dtype=bool), "waits"),
                    ("ron_all", raw["ron"], gm[:, :, None] & legal[:, None, :], "ron"),
                    ("ron_nongenbutsu", raw["ron"], gm[:, :, None] & legal[:, None, :] & (~gb), "ron"),
                    ("ron_riichi_nongenbutsu", raw["ron"], (gm & opp_ri)[:, :, None] & legal[:, None, :] & (~gb), "ron"),
                ]
                for task_name, truth_arr, mask_arr, field in task_specs:
                    if not mask_arr.any():
                        continue
                    truth = truth_arr[mask_arr].astype(np.float64)
                    p_l1 = preds["L1"][field][mask_arr].astype(np.float64).clip(1e-7, 1.0 - 1e-7)
                    for mname in models:
                        p = preds[mname][field][mask_arr].astype(np.float64).clip(1e-7, 1.0 - 1e-7)
                        ll = -np.where(truth > 0.5, np.log(p), np.log1p(-p))
                        br = (truth - p) ** 2
                        tv = np.abs(p - p_l1)
                        bins = np.minimum((10.0 * p).astype(np.int64), 9)
                        key = (subset, str(group), task_name, mname)
                        for j, w in enumerate((np.ones(len(p)), p, truth, ll, br, tv)):
                            stats[key][:, j] += np.bincount(bins, weights=w, minlength=10)
                        blocks[(key, block)] += [len(p), ll.sum(), br.sum(), tv.sum()]
                        yt_buf, yp_buf = score_buf[key]
                        if len(yt_buf) < MAX_AUPRC_SAMPLES:
                            rem = MAX_AUPRC_SAMPLES - len(yt_buf)
                            yt_buf.extend(truth[:rem].tolist())
                            yp_buf.extend(p[:rem].tolist())

    if not stats:
        raise ValueError("No evaluation samples found")

    metrics = {}
    transfer_matrix = defaultdict(lambda: defaultdict(dict))
    for (subset, group, task, mname), a in sorted(stats.items()):
        n = float(a[:, 0].sum())
        if n <= 0:
            continue
        nz = a[:, 0] > 0
        ece = float(np.sum(np.abs(a[nz, 1] - a[nz, 2])) / n)
        yt_b, yp_b = score_buf[(subset, group, task, mname)]
        ap = _auprc(np.asarray(yt_b), np.asarray(yp_b)) if yt_b else None
        row = dict(
            n=int(n),
            pos_rate=float(a[:, 2].sum() / n),
            nll=float(a[:, 3].sum() / n),
            brier=float(a[:, 4].sum() / n),
            auprc=ap,
            ece=ece,
            mean_marginal_tv_vs_L1=float(a[:, 5].sum() / n),
            calibration_bins=a[:, :3].tolist(),
        )
        metrics[f"{subset}/{group}/{task}/{mname}"] = row
        transfer_matrix[f"{subset}/{task}"][mname][group] = dict(nll=row["nll"], brier=row["brier"], auprc=ap, ece=ece)

    # Paired block CIs: compare every non-L1 model against L1, plus L1 against L0 and L0_bag.
    paired_deltas = {}
    by_slice = defaultdict(set)
    for (subset, group, task, mname) in stats:
        by_slice[(subset, group, task)].add(mname)
    for (subset, group, task), mset in sorted(by_slice.items()):
        pairs = []
        if "L0" in mset and "L1" in mset:
            pairs.append(("L0", "L1"))
        if "L0_bag" in mset and "L1" in mset:
            pairs.append(("L0_bag", "L1"))
        if "L0" in mset and "L0_bag" in mset:
            pairs.append(("L0", "L0_bag"))
        for m in sorted(mset):
            if m.startswith("L2_") and "L1" in mset:
                pairs.append(("L1", m))
        for old, new in pairs:
            diffs = []
            for (k, blk), v in blocks.items():
                if k != (subset, group, task, old) or v[0] <= 0:
                    continue
                w = blocks.get(( (subset, group, task, new), blk ))
                if w is not None and w[0] > 0:
                    diffs.append((w[1:3] - v[1:3]) / v[0])  # [delta_nll, delta_brier]; negative = new is better
            if diffs:
                paired_deltas[f"{subset}/{group}/{task}/{new}_minus_{old}"] = interval(diffs)

    save(args.out / "prediction_metrics.json", metrics)
    save(args.out / "transfer_matrix.json", {k: dict(v) for k, v in transfer_matrix.items()})
    save(args.out / "paired_nll_brier.json", paired_deltas)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for task in ("tenpai", "ron_all", "ron_nongenbutsu"):
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot([0, 1], [0, 1], color="gray", linestyle=":")
            for (subset, group, t, mname), a in sorted(stats.items()):
                if t != task or subset != "test":
                    continue
                nz = a[:, 0] > 0
                if nz.any():
                    ax.plot(a[nz, 1] / a[nz, 0], a[nz, 2] / a[nz, 0], marker=".", label=f"{group}/{mname}")
            ax.set(xlabel="Predicted probability", ylabel="Observed frequency", xlim=(0, 1), ylim=(0, 1), title=task)
            ax.legend(fontsize=6, ncol=2)
            fig.tight_layout()
            fig.savefig(args.out / f"calibration_{task}.png", dpi=160)
            plt.close(fig)
    except Exception:
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)

    pf = sub.add_parser("fit")
    pf.add_argument("data", type=Path)
    pf.add_argument("out", type=Path)
    pf.add_argument("--levels", nargs="*", default=["L0", "L0_bag", "L1"])
    pf.add_argument("--specialists", nargs="*", default=["Mortal582500"])
    pf.add_argument("--holdout", nargs="*", default=["S42"])
    pf.add_argument("--channels", type=int, default=192)
    pf.add_argument("--blocks", type=int, default=8)
    pf.add_argument("--dropout", type=float, default=0.1)
    pf.add_argument("--epochs", type=int, default=8)
    pf.add_argument("--specialist-epochs", type=int, default=4)
    pf.add_argument("--batch", type=int, default=256)
    pf.add_argument("--lr", type=float, default=1e-3)
    pf.add_argument("--specialist-lr", type=float, default=1e-4)
    pf.add_argument("--kl-coef", type=float, default=0.5, help="KL regularization toward frozen L1 for L2 specialists")
    pf.add_argument("--trunk-lr-scale", type=float, default=0.1, help="Relative trunk LR multiplier for L2 fine-tuning")
    pf.add_argument("--weight-decay", type=float, default=1e-2)
    pf.add_argument("--adapter-only", action="store_true")
    pf.add_argument("--max-train-games", type=int, default=0)
    pf.add_argument("--device", default="cpu")
    pf.add_argument("--seed", type=int, default=2623)

    pa = sub.add_parser("assess")
    pa.add_argument("data", type=Path)
    pa.add_argument("models", type=Path)
    pa.add_argument("out", type=Path)
    pa.add_argument("--human", type=Path)
    pa.add_argument("--batch", type=int, default=256)
    pa.add_argument("--device", default="cpu")

    args = p.parse_args()
    (fit if args.action == "fit" else assess)(args)
