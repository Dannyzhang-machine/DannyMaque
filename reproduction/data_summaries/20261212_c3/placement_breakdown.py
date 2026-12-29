"""Reanalyse the existing C3 games by final placement. No new games are played.

Run with Python and NumPy. The adjacent JSON contains pointwise paired intervals.
The setting with the highest mean Saint-3 score was identified on these games.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C3 = HERE.parent / "20261129_v2" / "C3"
SEED = 2026112900
DRAWS = 10_000
METRICS = ["first_pct", "second_pct", "third_pct", "fourth_pct",
           "mean_rank", "saint3_points", "rounded_score_component"]


def outcomes(key, delta, n_walls):
    """One row per wall after averaging the four focal seats."""
    idx = np.arange(4)
    rows, ids = [], []
    games = 0
    for part in sorted((C3 / "parts" / f"{key}_{delta:+.8g}").glob("*.npz")):
        with np.load(part) as d:
            ids.append(d["seeds"])
            games += int(d["unique_games"])
            rank = d["ranks"][:, idx, idx].astype(float)  # zero-based
            score = d["scores"][:, idx, idx]
            points = d["saint3"][:, idx, idx]
            rounded = -np.floor((25000.0 - score) / 1000)
            # The fourth-place bonus is 180 points below the affine extension.
            np.testing.assert_allclose(points, 135 - 70 * rank - 180 * (rank == 3) + rounded)
            rates = [(rank == k) * 100.0 for k in range(4)]
            rows.append(np.stack([*rates, rank + 1, points, rounded], axis=2).mean(axis=1))
    np.testing.assert_array_equal(np.concatenate(ids), SEED + np.arange(n_walls))
    return np.concatenate(rows), games


def peak(x, y):
    """Maximize the fitted quadratic on the tested range, including endpoints."""
    design = np.stack((x**2, x, np.ones_like(x)), axis=1)
    a, b, _ = np.moveaxis(y @ np.linalg.pinv(design).T, -1, 0)
    lo, hi = x.min(), x.max()
    vertex = np.divide(-b, 2 * a, out=np.zeros_like(a), where=a < -1e-12)
    edge = np.where((lo + hi) * a + b > 0, hi, lo)
    return np.where(a < -1e-12, np.clip(vertex, lo, hi), edge)


def interval(samples):
    return np.quantile(samples, [0.025, 0.975], axis=0).round(8).tolist()


def analyse():
    doc = json.loads((C3 / "summary.json").read_text(encoding="utf8"))
    grid = np.asarray(doc["grid"])
    zero = grid.tolist().index(0)
    n = doc["seeds"]
    keys = [k for k in doc["cells"] if k.startswith("it240__")]
    assert len(keys) == 6
    companion = "saint3__S42"
    values, counts = {}, {}
    for key in keys + [companion]:
        results = [outcomes(key, d, n) for d in grid]
        values[key] = np.stack([row for row, _ in results], axis=1)
        counts[key] = sum(count for _, count in results)
        change = (values[key] - values[key][:, [zero]]).mean(axis=0)
        np.testing.assert_allclose(-change[:, 4], doc["cells"][key]["rank"]["paired_gain"], atol=1e-10)
        np.testing.assert_allclose(change[:, 5], doc["cells"][key]["saint3"]["paired_gain"], atol=1e-10)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS) / n
    avg = np.mean([values[k] for k in keys], axis=0)
    result = dict(source="20261129_v2/C3/parts", seed=SEED, wall_count=n, bootstrap_draws=DRAWS,
                  notes="Fixed six lineups, all seats averaged within each shared wall. "
                        "Changes are relative to delta=0. Placement rates use percentage points, "
                        "mean rank uses smaller-is-better. Pointwise percentile intervals do not "
                        "adjust for choosing a setting on these same matches.",
                  lineups=keys, games_by_lineup=counts, settings={})
    for j, d in enumerate(grid):
        diff = avg[:, j] - avg[:, zero]
        parts = np.column_stack([-70 * diff[:, 4], -1.8 * diff[:, 3], diff[:, 6]])
        np.testing.assert_allclose(parts.sum(axis=1), diff[:, 5], atol=1e-9)
        means = {}
        for col, label in enumerate(METRICS):
            means[label] = dict(mean=round(float(avg[:, j, col].mean()), 8),
                                change=round(float(diff[:, col].mean()), 8),
                                change_ci95=interval(weights @ diff[:, col]))
        components = dict(zip(["affine_rank", "extra_fourth_penalty", "rounded_score"],
                              parts.mean(axis=0).round(8).tolist()))
        fourth = {k: round(float((values[k][:, j, 3] - values[k][:, zero, 3]).mean()), 8)
                  for k in keys}
        result["settings"][str(int(d))] = dict(metrics=means, saint3_change_components=components,
                                               fourth_change_pp_by_lineup=fourth)
    # Compare the two policy shifts on paired walls against M-CQL.
    shifts, boot_shifts = {}, {}
    for key in ("it240__S42", companion):
        diff = values[key] - values[key][:, [zero]]
        rank, s3 = -diff[:, :, 4], diff[:, :, 5]
        shifts[key] = peak(grid, s3.mean(axis=0)) - peak(grid, rank.mean(axis=0))
        np.testing.assert_allclose(shifts[key], doc["cells"][key]["settlement_shift"]["delta"])
        boot_shifts[key] = peak(grid, weights @ s3) - peak(grid, weights @ rank)
    result["fitted_shift_difference_against_M_CQL"] = dict(
        contrast="Saint-3 policy minus symmetric-rank policy",
        estimate=round(float(shifts[companion] - shifts["it240__S42"]), 8),
        ci95=interval(boot_shifts[companion] - boot_shifts["it240__S42"]))
    return result


if __name__ == "__main__":
    output = HERE / "placement_breakdown.json"
    output.write_text(json.dumps(analyse(), indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(output)
