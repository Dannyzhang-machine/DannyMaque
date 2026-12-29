"""GRP 指标、温度校准与边界局面检查。

    python -m mjgrp.evaluate --ckpt runs/grp_tf/best.pt --split valid_select
    python -m mjgrp.evaluate --ckpt runs/grp_tf/best.pt --fit-temperature   # 在 valid_calib 上拟合温度并写回
    python -m mjgrp.evaluate --ckpt runs/grp_tf/best.pt --split test --allow-test   # 设计冻结后才看

指标（越小越好，除非另注）：
- perm_nll        真实最终排列的负对数似然，按“每半庄总权重 1”加权（即训练目标）；均匀猜测为 ln24≈3.178
- perm_nll_pos    同上，但每个边界等权
- rank_nll        每家名次边缘分布的负对数似然（4 类，均匀为 ln4≈1.386）
- rank_brier      每家名次的 Brier 分数
- rank_ece        每家名次概率的期望校准误差（15 个等宽桶）
- utility_mse     期望效用与真实效用的均方误差；恒猜 0 的基线为 0.556
- by_round / by_platform  分层的 perm_nll_pos，重点看南4（all-last）与西入
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .dataset import GRPData
from .model import GRPConfig, GRPModel

ROUND_GROUPS = [("east", 0, 3), ("south1-3", 4, 6), ("south4_all_last", 7, 7), ("west_plus", 8, 15)]
PLATFORM_NAMES = ["tenhou", "majsoul"]
UTILITY_ZERO_BASELINE = (1 + 1 / 9 + 1 / 9 + 1) / 4


class MetricAccumulator:
    def __init__(self, device, n_bins: int = 15):
        self.device = device
        self.n_bins = n_bins
        z = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=device)  # noqa: E731
        self.scalars = z(9)  # w_nll, w_mse, games, pos_nll, pos_count, rank_nll, brier, pos_mse, top_correct
        self.bins = z(3, n_bins)  # sum_conf, sum_hit, count
        self.round_groups = z(2, len(ROUND_GROUPS))
        self.platforms = z(2, 2)

    @torch.no_grad()
    def update(self, log_probs, target, lengths, x, platform, perm_utility, rank_onehot):
        B, T, _ = log_probs.shape
        mask = torch.arange(T, device=log_probs.device)[None, :] < lengths[:, None]
        maskf = mask.double()
        weight = maskf / lengths[:, None].double()
        lp = log_probs.double()
        nll = -lp.gather(-1, target[:, None, None].expand(B, T, 1)).squeeze(-1)
        probs = lp.exp()
        pred_u = probs @ perm_utility.double()
        true_u = perm_utility.double()[target][:, None, :]
        mse = (pred_u - true_u).pow(2).mean(-1)
        rank_p = torch.einsum("btk,ksr->btsr", probs, rank_onehot.double())  # [B,T,4,4]
        true_rank = rank_onehot.double()[target][:, None]  # [B,1,4,4]
        rank_nll = -(true_rank * rank_p.clamp_min(1e-12).log()).sum(-1).mean(-1)
        brier = (rank_p - true_rank).pow(2).sum(-1).mean(-1)
        top = (lp.argmax(-1) == target[:, None]).double()
        self.scalars += torch.stack([
            (weight * nll).sum(), (weight * mse).sum(), torch.tensor(float(B), dtype=torch.float64, device=self.device),
            (maskf * nll).sum(), maskf.sum(), (maskf * rank_nll).sum(), (maskf * brier).sum(), (maskf * mse).sum(),
            (maskf * top).sum()])
        conf = rank_p[mask].flatten()
        hit = true_rank.expand_as(rank_p)[mask].flatten()
        bucket = (conf * self.n_bins).long().clamp(max=self.n_bins - 1)
        self.bins[0].index_add_(0, bucket, conf)
        self.bins[1].index_add_(0, bucket, hit)
        self.bins[2].index_add_(0, bucket, torch.ones_like(conf))
        round_idx = x[..., 0].long()
        for g, (_, lo, hi) in enumerate(ROUND_GROUPS):
            m = maskf * ((round_idx >= lo) & (round_idx <= hi)).double()
            self.round_groups[0, g] += (m * nll).sum()
            self.round_groups[1, g] += m.sum()
        for p in range(2):
            m = maskf * (platform == p).double()[:, None]
            self.platforms[0, p] += (m * nll).sum()
            self.platforms[1, p] += m.sum()

    def all_reduce(self):
        if dist.is_available() and dist.is_initialized():
            for tensor in (self.scalars, self.bins, self.round_groups, self.platforms):
                dist.all_reduce(tensor)

    def result(self) -> dict:
        s = self.scalars.tolist()
        games, positions = max(s[2], 1.0), max(s[4], 1.0)
        bins = self.bins
        count = bins[2].clamp_min(1)
        ece = float(((bins[0] / count - bins[1] / count).abs() * bins[2]).sum() / bins[2].sum().clamp_min(1))
        out = {
            "perm_nll": s[0] / games, "utility_mse": s[1] / games, "games": int(s[2]), "boundaries": int(s[4]),
            "perm_nll_pos": s[3] / positions, "rank_nll": s[5] / positions, "rank_brier": s[6] / positions,
            "utility_mse_pos": s[7] / positions, "perm_top1_acc": s[8] / positions, "rank_ece": ece,
            "baseline_uniform_perm_nll": math.log(24), "baseline_zero_utility_mse": UTILITY_ZERO_BASELINE,
            "by_round": {name: (float(self.round_groups[0, g] / self.round_groups[1, g]) if self.round_groups[1, g] > 0 else None)
                         for g, (name, _, _) in enumerate(ROUND_GROUPS)},
            "by_platform": {name: (float(self.platforms[0, p] / self.platforms[1, p]) if self.platforms[1, p] > 0 else None)
                            for p, name in enumerate(PLATFORM_NAMES)},
            "reliability": [{"bin": i, "mean_conf": float(bins[0, i] / bins[2, i]), "freq": float(bins[1, i] / bins[2, i]),
                             "count": int(bins[2, i])} for i in range(self.n_bins) if bins[2, i] > 0],
        }
        return out


def unwrap(model):
    return model.module if hasattr(model, "module") else model


@torch.no_grad()
def evaluate(model, data: GRPData, game_idx: torch.Tensor, batch_games: int = 4096, calibrated: bool = True,
             autocast_dtype=None) -> MetricAccumulator:
    """在给定半庄上累积指标（不做跨卡归约；DDP 时由调用方 all_reduce）。"""
    core = unwrap(model)
    was_training = model.training
    model.eval()
    acc = MetricAccumulator(data.device)
    for start in range(0, len(game_idx), batch_games):
        idx = game_idx[start:start + batch_games]
        x, platform, target, lengths = data.batch(idx)
        with torch.autocast(data.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            logits = model(x, platform)
        log_probs = core.calibrated_log_probs(logits) if calibrated else F.log_softmax(logits.float(), -1)
        acc.update(log_probs, target, lengths, x, platform, core.perm_utility, core.rank_onehot)
    model.train(was_training)
    return acc


@torch.no_grad()
def fit_temperature(model, data: GRPData, game_idx: torch.Tensor, batch_games: int = 4096) -> float:
    """在独立的 valid_calib 上拟合单个温度 T，最小化按半庄加权的排列 NLL。"""
    core = unwrap(model)
    model.eval()
    logits_all, target_all, weight_all = [], [], []
    for start in range(0, len(game_idx), batch_games):
        x, platform, target, lengths = data.batch(game_idx[start:start + batch_games])
        logits = model(x, platform).float()
        T = logits.shape[1]
        mask = torch.arange(T, device=logits.device)[None, :] < lengths[:, None]
        logits_all.append(logits[mask])
        target_all.append(target[:, None].expand(-1, T)[mask])
        weight_all.append((1.0 / lengths[:, None].float()).expand(-1, T)[mask])
    logits, target, weight = torch.cat(logits_all), torch.cat(target_all), torch.cat(weight_all)
    log_t = torch.zeros((), device=logits.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        with torch.enable_grad():
            loss = (weight * F.cross_entropy(logits / log_t.exp(), target, reduction="none")).sum() / weight.sum()
            loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_t.detach().exp())
    core.temperature.fill_(temperature)
    return temperature


# 边界局面：只给一个边界（无历史），检查名次分布是否合理
BOUNDARY_CASES = [
    ("东1局开局，四家 25000", 0, 0, 0, (25000, 25000, 25000, 25000)),
    ("南4局（座位3为庄）四家同点，同点按座位", 7, 0, 0, (25000, 25000, 25000, 25000)),
    ("南4局 一位领先 4000", 7, 0, 0, (32000, 28000, 22000, 18000)),
    ("南4局 一位领先 300", 7, 0, 0, (30200, 29900, 21000, 18900)),
    ("南4局 大分差", 7, 0, 0, (45000, 30000, 15000, 10000)),
    ("南4局 无人到 30000（可能西入）", 7, 0, 0, (29000, 28000, 22000, 21000)),
    ("南1局 座位0大幅领先", 4, 0, 0, (50000, 20000, 15000, 15000)),
    ("东4局 座位3（庄）连庄 3 本场", 3, 3, 1, (18000, 22000, 21000, 38000)),
]


@torch.no_grad()
def boundary_report(model, device, platform: int = 1) -> list[dict]:
    core = unwrap(model)
    model.eval()
    rows = []
    for name, round_idx, honba, kyotaku, scores in BOUNDARY_CASES:
        x = torch.tensor([[[round_idx, honba, kyotaku] + [s // 100 for s in scores]]], dtype=torch.int16, device=device)
        log_probs = core.calibrated_log_probs(model(x, torch.tensor([platform], device=device)))[0, 0]
        rank_p = core.rank_probs(log_probs)
        rows.append({
            "case": name, "scores": scores, "round_idx": round_idx, "honba": honba, "kyotaku": kyotaku,
            "rank_probs": [[round(float(p), 4) for p in seat] for seat in rank_p],
            "expected_utility": [round(float(u), 4) for u in core.expected_utility(log_probs)],
        })
    return rows


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GRPModel(GRPConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=here / "data" / "grp_v1.npz")
    parser.add_argument("--split", default="valid_select", choices=["train", "valid_select", "valid_calib", "test"])
    parser.add_argument("--allow-test", action="store_true", help="test 只在设计冻结后使用")
    parser.add_argument("--fit-temperature", action="store_true", help="在 valid_calib 拟合温度并写回 checkpoint")
    parser.add_argument("--uncalibrated", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None, help="报告 JSON（默认写在 checkpoint 旁）")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test 划分只在设计冻结后使用；确认后加 --allow-test")

    device = torch.device(args.device)
    model, ckpt = load_checkpoint(args.ckpt, device)
    data = GRPData(args.data, device)
    report = {"checkpoint": str(args.ckpt), "data": str(args.data), "split": args.split}
    if args.fit_temperature:
        before = evaluate(model, data, data.indices("valid_calib"), calibrated=False).result()["perm_nll"]
        temperature = fit_temperature(model, data, data.indices("valid_calib"))
        after = evaluate(model, data, data.indices("valid_calib"), calibrated=True).result()["perm_nll"]
        ckpt["model"] = model.state_dict()
        ckpt["temperature"] = temperature
        torch.save(ckpt, args.ckpt)
        report["temperature_fit"] = {"temperature": temperature, "valid_calib_perm_nll_before": before,
                                     "valid_calib_perm_nll_after": after}
    report["temperature"] = float(model.temperature)
    report["metrics"] = evaluate(model, data, data.indices(args.split), calibrated=not args.uncalibrated).result()
    report["boundary_cases_majsoul"] = boundary_report(model, device, platform=1)
    out = args.out or args.ckpt.with_name(f"eval_{args.split}.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    m = report["metrics"]
    print(f"[{args.split}] perm_nll {m['perm_nll']:.4f}（均匀 {m['baseline_uniform_perm_nll']:.4f}）"
          f"  rank_nll {m['rank_nll']:.4f}  ECE {m['rank_ece']:.4f}  utility_mse {m['utility_mse']:.4f}"
          f"（恒 0 基线 {m['baseline_zero_utility_mse']:.4f}）")
    print("分层 perm_nll_pos：", {k: (round(v, 4) if v is not None else None) for k, v in m["by_round"].items()})
    print(f"报告写入 {out}")


if __name__ == "__main__":
    main()
