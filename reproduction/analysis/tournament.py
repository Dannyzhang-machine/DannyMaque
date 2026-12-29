"""Reproduce Table 2 and the pooled fit in S4.5 from simulated placements.

Each row is one wall. The four rows of places within a wall follow the four
rotations, with columns aligned to the policy order of the initial seating.
Use --bootstrap to reproduce the Elo intervals with 200 Poisson resamples.
"""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np


def elo(wins, reference):
    """Bradley--Terry maximum likelihood on the Elo scale."""
    totals = wins + wins.T
    strength = np.zeros(len(wins))
    for _ in range(25):
        prob = 1 / (1 + np.exp(strength[None, :] - strength[:, None]))
        gradient = (wins - totals * prob).sum(axis=1)
        if np.max(np.abs(gradient)) < 1e-8:
            break
        info = totals * prob * (1 - prob)
        h = np.diag(info.sum(axis=1)) - info
        strength += np.linalg.solve(h + 1 / len(strength), gradient)
        strength -= strength.mean()
    else:
        raise ArithmeticError("Bradley--Terry fit failed to converge")
    return 1500 + (strength - strength[reference]) * (400 / np.log(10)), prob


def main(bootstrap):
    with np.load(Path(__file__).with_suffix(".npz"), allow_pickle=False) as data:
        names = data["names"].tolist()
        q, places = data["policies"].astype(int), data["places"]
        hands, won, dealt = data["hands"], data["won"], data["dealt_in"]

    n = len(names)
    assert q.shape == (329004, 4) and places.shape == (len(q), 4, 4)
    assert np.all(np.sort(places, axis=2) == [1, 2, 3, 4])
    assert np.all(np.diff(np.sort(q, axis=1), axis=1) > 0)
    assert np.all(np.bincount(q.ravel(), minlength=n) == 33744)
    policies = ["pi0", "rl_v1", "it240", "M-Unseen"]
    base, rl, paired, unseen = [names.index(v) for v in policies]
    games = 4 * np.bincount(q.ravel())

    def mean(x):
        return np.bincount(q.ravel(), x.sum(axis=1).ravel()) / games

    placement = mean(places)
    first, fourth = mean(places == 1), mean(places == 4)
    # Count how many of the four rotations put i ahead of j on each wall.
    pairs = list(permutations(range(4), 2))
    keys = np.stack([q[:, i] * n + q[:, j] for i, j in pairs], axis=1).ravel()
    ahead = np.stack([(places[:, :, i] < places[:, :, j]).sum(axis=1)
                      for i, j in pairs], axis=1).astype(float)

    def aggregate(values):
        return np.bincount(keys, weights=values.ravel(), minlength=n*n).reshape(n, n)

    wins = aggregate(ahead)
    total = wins + wins.T
    upper = np.triu_indices(n, 1)
    assert np.all(total[upper] == 10656)
    ratings, predicted = elo(wins, base)
    obs = wins[upper] / total[upper]
    walls = total[upper] / 4
    se = np.sqrt((aggregate(ahead**2)[upper] / walls / 16 - obs**2) / walls)
    residual = obs - predicted[upper]
    print(f"{n} policies, {4*len(q):,} matches, {len(obs)} pairs")
    print("Sum of squared standardized residuals: %.3f" % np.sum((residual/se)**2))
    print("Residual SD and RMS sampling error (pp): %.3f, %.3f" %
          (100 * residual.std(), 100 * np.mean(se**2)**0.5))
    if bootstrap:
        rng = np.random.default_rng(1)
        samples = [elo(aggregate(ahead * rng.poisson(1, (len(q), 1))), base)[0]
                   for _ in range(200)]
        half_width = 1.96 * np.std(samples, axis=0)

    print("Policy      Elo       Mean place   First   Fourth    Win   Deal-in (%)")
    for i in [base, rl, paired, *range(3, 32, 4), *[names.index(x) for x in
              ("M-DQN", "M-CQL", "M-Deep", "M-Unseen")]]:
        ci = f" +/- {half_width[i]:.1f}" if bootstrap and i != base else ""
        print(f"{names[i]:10s} {ratings[i]:6.1f}{ci:8s} {placement[i]:.3f} "
              f"{first[i]:8.1%} {fourth[i]:7.1%} {won[i]/hands[i]:7.1%} "
              f"{dealt[i]/hands[i]:7.1%}")
    for a, b in [(base, rl), (rl, paired), (base, paired)]:
        print(f"{names[a]} to {names[b]}, gain in places: {placement[a]-placement[b]:.8f}")
    for i in (paired, base):
        print(f"{names[i]} ahead of M-Unseen: {wins[i, unseen]/total[i, unseen]:.4%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Recompute the Elo intervals")
    main(parser.parse_args().bootstrap)
