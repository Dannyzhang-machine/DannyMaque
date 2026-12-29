"""Exp 5: Finite-opponent security hierarchy (3v1, 2v2 adjacent/across, 1v3) vs 2.5 threshold."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import interval, save, utilities
from tables import games


def run(folder: Path, out: Path, target: str = "p"):
    samples = defaultdict(lambda: defaultdict(list))
    for row in games(folder):
        indices = [i for i, name in enumerate(row["seats"]) if name == target]
        if not indices:
            continue
        ranks = np.asarray(row["ranks"], dtype=np.float64)[indices] + 1.0
        ru, su = utilities(row["scores"], row["ranks"])
        samples[row["arm"]][row["seed"]].append([
            float(ranks.mean()),
            float((2.5 - ranks).sum()),
            float(ru[indices].sum()),
            float(su[indices].mean()),
        ])

    if not samples:
        raise ValueError(f"No seats matched target={target!r}")

    result = {}
    for arm, seeds in sorted(samples.items()):
        est = interval([np.mean(v, axis=0) for v in seeds.values()])
        ci = est["ci95"]
        # Strictly violated 2.5 security if 95% CI upper bound for centered payoff < 0.
        violated_25 = bool(ci is not None and ci[1][1] < 0.0)
        result[arm] = dict(
            columns=["mean_target_rank", "total_2p5_minus_rank", "total_centered_utility", "mean_saint3_pt"],
            estimate=est,
            strictly_below_2p5_security=violated_25,
        )
    save(out, dict(target=target, arms=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--target", default="p")
    a = p.parse_args()
    run(a.games, a.out, target=a.target)
