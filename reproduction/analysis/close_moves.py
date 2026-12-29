"""Reproduce the full and close-pair correlations in S4.8.

Run without options on the anonymized block moments. Use --refresh with
the original signal_v2 blocks to repeat move selection and aggregation.
"""
import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "explanation/runs/signal_v2"
SUMMARY = Path(__file__).with_suffix(".npz")
SOURCES = ("L-3", "L-2", "L-1", "L0", "L+1", "L+2", "L+3")
GAP = 0.015  # Half the width of the central bin in Fig. 5c, in places.


def moments(values, weights):
    # Values have dimensions position, move, opponent type, wall.
    left, right = np.split(values, 2, axis=-1)
    x = np.einsum("n,nai,naj->ij", weights, left.mean(-1), right.mean(-1))
    return (x + x.T) / 2


def all_pairs(values, weights):
    # Average over all distinct pairs of held-out walls to remove dependence
    # on a particular split when the differences between moves are small.
    k = values.shape[-1]
    total = values.sum(-1)
    all_products = np.einsum("n,ni,nj->ij", weights, total, total)
    same_wall = np.einsum("n,nik,njk->ij", weights, values, values)
    return (all_products - same_wall) / (k * (k - 1))


def block(path):
    with np.load(path) as data:
        assert data["errors"] == 0
        mask, seat = data["mask"], data["meta"][:, 1]
        # The rank array packs legal moves in action-code order.
        rows, moves = np.nonzero(data["cand"] & ~data["explore"] & ~data["audit"][:, None])
        packed = mask.cumsum(1)[rows, moves] - 1
        q = np.full((len(mask), mask.sum(1).max(), 5, 32), np.nan)
        q[rows, packed] = -data["rank"][rows, packed, :, :, seat[rows]]
        assert np.isfinite(q[rows, packed]).all()
        keep = np.bincount(rows, minlength=len(mask)) >= 2
        q, w = q[keep], data["weight"][keep]
    n = np.isfinite(q[:, :, 0, 0]).sum(1)
    centered = np.nan_to_num(q - np.nanmean(q, axis=1, keepdims=True))
    full = moments(centered, w / n)

    # Choose and screen the two leaders using only the eight grouping walls.
    score = np.nan_to_num(q[..., :8].mean((2, 3)), nan=-np.inf)
    a, b = np.argsort(-score, axis=1, kind="stable")[:, :2].T
    i = np.arange(len(w))
    close = score[i, a] - score[i, b] <= GAP
    # The two centered values on held-out walls are +/- half the difference.
    half_gap = (q[i, a, :, 8:] - q[i, b, :, 8:]) / 2
    subset = moments(half_gap[close, None], w[close])
    pooled = all_pairs(half_gap[close], w[close])
    return (full, subset, pooled), (w.sum(), w[close].sum(), w[close].sum()), (len(w), close.sum(), close.sum())


def refresh():
    cross = np.zeros((7, 200, 3, 5, 5))
    weight = np.zeros(cross.shape[:3])
    count = np.zeros_like(weight, dtype=int)
    for m, source in enumerate(SOURCES):
        paths = sorted((ROOT / source).glob("[0-9]*.npz"))
        assert len(paths) == (200 if source in ("L-3", "L0", "L+3") else 160)
        for path in paths:
            i = m, int(path.stem)
            cross[i], weight[i], count[i] = block(path)
    assert count[:, :, 0].sum() == 160409
    np.savez_compressed(SUMMARY, cross=cross, weight=weight, count=count)


def report():
    with np.load(SUMMARY) as data:
        cross, weight, count = data["cross"], data["weight"], data["count"]
    # Match the source weights and paired block resampling in direct_v2.py.
    per_block = (cross / weight.sum(1)[:, None, :, None, None]).mean(0)
    size = len(per_block)
    draws = np.random.default_rng(0).multinomial(size, np.full(size, 1 / size), size=2000)
    x = np.einsum("sb,bkij->skij", np.vstack((np.ones(size), draws)), per_block)
    d = x.diagonal(axis1=-2, axis2=-1)
    scale = np.sqrt(np.where(d > 0, d, np.nan))
    i, j = np.triu_indices(5, 1)
    rho = (x[..., i, j] / (scale[..., i] * scale[..., j])).mean(-1)
    for k, label in enumerate(("All candidates", "Close pair, split", "Close pair, all distinct walls")):
        samples = rho[1:, k]
        missing = np.isnan(samples).sum()
        lo, hi = np.nanquantile(samples, [.025, .975])
        print(f"{label}: {count[..., k].sum():,} positions, "
              f"mean correlation {rho[0, k]:.5f} [{lo:.5f}, {hi:.5f}] "
              f"({missing} undefined of {len(samples)} bootstrap estimates)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    if parser.parse_args().refresh:
        refresh()
    report()
