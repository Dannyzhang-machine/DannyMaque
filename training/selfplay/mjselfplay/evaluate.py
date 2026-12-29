"""duplicate 1v3 评估。

    python -m mjselfplay.evaluate --challenger mortal:../../models/baselines/mortal_s42/s42-inference.pth \\
        --champion mortal:../../models/baselines/mortal_community/mortal_582500.pth --seeds 250

每个种子用同一副牌山打 4 局，挑战者轮流坐四个座位，其余三席是对手；种子按 block 个一组。
每组的平均顺位是一个观测，95% 区间按组间方差算（同一种子的 4 局被绑在同一组里，不当作独立样本）。
两个挑战者用同样的种子块评估时，可以用 paired_difference 做配对比较。
挑战者与对手可以各给一组引擎实例（每个线程一对），种子块就分给几个线程同时跑，结果与逐块跑相同。
天凤段位分 [90, 45, 0, −135]（鳳凰卓）只作参考。
结果里的 style 是挑战者的打法（mjselfplay.style）：副露率、副露局与门清局的和了率、放铳率、得失点。
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from collections import Counter

from .engines import MortalOpponent, PolicyEngine, QRerankEngine, load_policy
from .rollout import play, run_slots
from .style import seat_style, summarize_style

RANK_PT = np.array([90.0, 45.0, 0.0, -135.0])
EVAL_KEY = 0x6576  # 评估专用的牌山 key，与训练 rollout 的种子空间分开


def duplicate_eval(challenger, champion, *, seed_start: int, n_seeds: int, block: int = 25,
                   log_root: Path | None = None) -> dict:
    """challenger / champion：一个引擎，或等长的引擎列表（第 i 个线程用第 i 对）。"""
    pairs = (list(zip(challenger, champion)) if isinstance(challenger, (list, tuple))
             else [(challenger, champion)])
    tmp = Path(tempfile.mkdtemp(prefix="dup_eval_", dir=log_root))
    tasks = [(s, min(block, seed_start + n_seeds - s)) for s in range(seed_start, seed_start + n_seeds, block)]

    def run(task, slot):
        s, k = task
        ch, op = pairs[slot]
        logs, rankings = play(ch, op, seed_start=s, seed_count=k, key=EVAL_KEY, log_dir=tmp / f"games{s}")
        style = Counter()
        for g in logs:
            style.update(seat_style(g.path, g.learner_seats[0]))
        return np.asarray(rankings, dtype=float), style

    try:
        out = run_slots(tasks, len(pairs), run)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ranks = [r for r, _ in out]
    style = sum((c for _, c in out), Counter())
    blocks = [float((r * np.arange(1, 5)).sum() / r.sum()) for r in ranks]
    return summarize(blocks, np.sum(ranks, axis=0), seed_start, n_seeds, block) | {
        "style": summarize_style(style), "style_counts": dict(style)}


def _ci(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    if len(a) < 2:
        return float(a.mean()), float("nan")
    return float(a.mean()), float(1.96 * a.std(ddof=1) / math.sqrt(len(a)))


def summarize(blocks: list[float], counts: np.ndarray, seed_start: int, n_seeds: int, block: int) -> dict:
    mean, half = _ci(blocks)
    games = counts.sum()
    return {"avg_rank": mean, "ci95": half, "rank_rate": (counts / games).tolist(), "games": int(games),
            "pt": float((counts * RANK_PT).sum() / games), "blocks": blocks,
            "seed_start": seed_start, "n_seeds": n_seeds, "block": block}


def paired_difference(a: dict, b: dict) -> dict:
    """同样种子块上两个挑战者的平均顺位差 a − b（负数表示 a 更好）。"""
    if (a["seed_start"], a["n_seeds"], a["block"]) != (b["seed_start"], b["n_seeds"], b["block"]):
        raise ValueError("两次评估的种子块不同，不能配对比较")
    mean, half = _ci([x - y for x, y in zip(a["blocks"], b["blocks"])])
    return {"diff": mean, "ci95": half}


def make_engine(spec: str, device: torch.device, name: str, temperature: float = 0.0):
    """'mortal:<路径>'、'policy:<路径>'，或 'qrerank:<出牌模型>::<推演 Q>::<τ>'（出牌模型 + 推演 Q 换手，贪心）。"""
    kind, path = spec.split(":", 1)
    if kind == "mortal":
        return MortalOpponent(Path(path), device, name=name, temperature=temperature)
    if kind == "policy":
        return PolicyEngine(load_policy(Path(path), device), device, name=name, temperature=temperature)
    if kind == "qrerank":
        from .qmodel import load_q  # noqa: PLC0415

        pol, qp, tau = path.split("::")
        return QRerankEngine(load_policy(Path(pol), device), load_q(Path(qp), device), device, name=name, tau=float(tau))
    raise ValueError(f"未知引擎类型 {kind}（mortal / policy / qrerank）")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenger", required=True)
    parser.add_argument("--champion", required=True)
    parser.add_argument("--seeds", type=int, default=250, help="种子数（局数 = 4 × 种子数）")
    parser.add_argument("--seed-start", type=int, default=1_000_000)
    parser.add_argument("--block", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=None, help="结果 JSON")
    args = parser.parse_args(argv)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    challenger = make_engine(args.challenger, device, "challenger")
    champion = make_engine(args.champion, device, "champion")
    r = duplicate_eval(challenger, champion, seed_start=args.seed_start, n_seeds=args.seeds, block=args.block)
    r |= {"challenger": args.challenger, "champion": args.champion}
    print(f"挑战者平均顺位 {r['avg_rank']:.4f} ± {r['ci95']:.4f}（{r['games']} 局，"
          f"一~四位 {' / '.join(f'{x:.3f}' for x in r['rank_rate'])}，段位分 {r['pt']:+.1f}）")
    st = r["style"]
    print(f"打法：和了 {st['win']:.3f} 放铳 {st['deal_in']:.3f} 立直 {st['riichi']:.3f} 副露 {st['call']:.3f}；"
          f"副露局 和了 {st['open']['win']:.3f} 放铳 {st['open']['deal_in']:.3f} 平均 {st['open']['delta']:+.0f} 点")
    if args.out:
        args.out.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
