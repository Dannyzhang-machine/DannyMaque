"""Reproduce the margin estimates in S4.5 from anonymous wall counts.

Run with --refresh to rebuild the counts from the 39-policy tournament.
A wall can contribute several eligible pairs. Keep all of them together
in a resample, as well as the four cyclic rotations of each lineup.
"""
from itertools import permutations
from pathlib import Path
import argparse

import numpy as np

SUMMARY = Path(__file__).with_name("lineup_margins.csv")
MATCHES = Path(__file__).resolve().parents[2] / "explanation/runs/d_elo_20261222/games.npz"
GROUPS = ("bold", "mixed", "cautious")
SEED = 20261229


def counts(seats, ranks, final_only):
    # The schedule lists four snapshots of each of these eight runs,
    # followed by seven reference policies.
    theta = np.r_[np.repeat([-3, -2, -1, 0, 0, 1, 2, 3], 4), np.zeros(7)]
    models = seats[:, 0, :]
    assert all(np.array_equal(np.roll(models, -j, axis=1), seats[:, j]) for j in range(4))
    total = sum(np.roll(ranks[:, j].astype(np.int64), j, axis=1) for j in range(4))
    profile = theta[models]
    eligible = (models % 4 == 3) if final_only else np.ones_like(models, dtype=bool)
    # Each record holds the stratum, number of pairs and summed place
    # difference over all pairs and rotations. Stratum 3 is ineligible.
    rows = np.zeros((len(models), 3), dtype=np.int64)
    rows[:, 0] = 3
    for i, j in permutations(range(4), 2):
        others = profile[:, [k for k in range(4) if k not in (i, j)]]
        selected = ((profile[:, i] <= -2) & (profile[:, j] >= 2) &
                    eligible[:, i] & eligible[:, j] & (others != 0).all(axis=1))
        group = (others[selected] > 0).sum(axis=1)
        assert np.all((rows[selected, 0] == 3) | (rows[selected, 0] == group))
        rows[selected, 0] = group
        rows[selected, 1] += 1
        rows[selected, 2] += total[selected, j] - total[selected, i]
    unique, n = np.unique(rows, axis=0, return_counts=True)
    return np.column_stack([np.full(len(n), int(final_only)), unique, n])


def refresh():
    with np.load(MATCHES) as data:
        seats = data["seats"].reshape(-1, 4, 4)
        ranks = data["rank"].reshape(-1, 4, 4)
    assert seats.shape == ranks.shape == (329004, 4, 4)
    out = np.vstack([counts(seats, ranks, final) for final in (False, True)])
    np.savetxt(SUMMARY, out, fmt="%d", delimiter=",",
               header="final_only,stratum,n_pairs,summed_margin,n_walls")


def report(final_only):
    rows = np.loadtxt(SUMMARY, delimiter=",", dtype=np.int64)
    group, pairs, margin, n = rows[rows[:, 0] == int(final_only), 1:].T
    assert n.sum() == 329004

    def estimate(weights):
        means = []
        for j in range(3):
            chosen = group == j
            w = weights[..., chosen]
            means.append((w @ margin[chosen]) / (4 * (w @ pairs[chosen])))
        return np.stack([*means, means[2] - means[0]], axis=-1)

    rng = np.random.default_rng(SEED)
    draws = np.vstack([estimate(rng.multinomial(n.sum(), n/n.sum(), size=5000))
                       for _ in range(20)])
    print("Final stage" if final_only else "All stages")
    print("Group, mean, standard error, 95% percentile interval")
    for name, m, se, (lo, hi) in zip((*GROUPS, "cautious - bold"), estimate(n),
                                    draws.std(axis=0, ddof=1),
                                    np.quantile(draws, [.025, .975], axis=0).T):
        print(f"{name:16s} {m:+.6f} {se:.6f} [{lo:+.6f}, {hi:+.6f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    if parser.parse_args().refresh:
        refresh()
    report(False)
    report(True)
