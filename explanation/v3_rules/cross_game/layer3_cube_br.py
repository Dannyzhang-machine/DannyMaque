"""Exact public and private doubling-cube experiments."""
import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
from h1_games import CUBE_POLICIES, _post_reroll_dist, _stage2_win_matrix, cube_exact_cell
from protocol import KS, dispersion, probit
from shared_stats import interaction, load_common

TOL = 1e-12
TOTALS = np.arange(2, 13)
WIN, TIE = (matrix[2:, 2:] for matrix in _stage2_win_matrix())
LOSS = 1 - WIN - TIE
P0 = WIN + TIE / 2
P1 = 1 - P0
RANK = np.array([-.5, -.5, 0, .5, .5])
RAW = np.arange(-2, 3)
VALUES = {"rank": RANK, "raw": RAW}

PUBLIC_GRID = tuple(product(range(4, 8), [k / 100 for k in range(20, 100, 5)] + [2.0],
                            [k / 100 for k in range(5, 51, 5)]))
# Hidden policies use (reroll, double total, take total, bluff probability).
HIDDEN_GRID = tuple(product(range(4, 8), range(5, 14), range(3, 12), (0., .10, .25, .50)))
HIDDEN_POLICIES = (
    ("opt_cal", 6, 8, 6, .10),
    ("opt_bluff", 6, 6, 5, .50),
    ("opt_tight", 6, 8, 8, 0.),
    ("opt_station", 6, 8, 3, 0.),
    ("sub_bluff", 5, 7, 7, .25),
    ("sub_tight", 7, 8, 9, 0.),
    ("weak_cautious", 4, 8, 6, 0.),
)
ADAPTIVE = (0, 1, 5)
PUBLIC = ("cube2_off", "cube2_on")
HIDDEN = ("cube2_hidden_off", "cube2_hidden_on", "cube2_hidden_honest")


def strategic(matrix):
    """Exact ordered-column regret and mixed second-difference maximum."""
    assert np.all(np.diag(matrix) == 0)
    differences = matrix[:, None, :] - matrix[None, :, :]
    eps_max = float(np.ptp(differences, axis=-1).max())
    best = matrix.argmax(axis=0)
    regret = matrix.max(axis=0)[None, :] - matrix[best, :]
    off = ~np.eye(len(matrix), dtype=bool)
    g_max = float(regret.max())
    assert 0 <= g_max <= eps_max + TOL
    return dict(eps_max=eps_max, G_max=g_max, G_mean=float(regret[off].mean()))


@lru_cache(maxsize=None)
def race_dist(threshold):
    return _post_reroll_dist(threshold)[2:]


def hidden_offer(params, variant):
    double_at, bluff = params[..., 1, None], params[..., 3, None]
    offer = np.where(TOTALS >= double_at, 1., bluff)
    if variant == HIDDEN[0]:
        return np.zeros_like(offer)
    if variant == HIDDEN[2]:
        return offer * (TOTALS >= 8)
    return offer


def seat_distribution(first, second, variant):
    """Return seat-0 PMFs for broadcastable arrays of unnamed policy tuples."""
    first, second = np.asarray(first), np.asarray(second)
    a = np.array([race_dist(int(r)) for r in first[..., 0].flat])
    b = np.array([race_dist(int(r)) for r in second[..., 0].flat])
    mass = a.reshape(first.shape[:-1] + (11, 1)) * b.reshape(second.shape[:-1] + (1, 11))

    if variant in (PUBLIC[0], HIDDEN[0]):
        return np.stack([(mass * p).sum(axis=(-1, -2)) for p in (0, LOSS, TIE, WIN, 0)],
                        axis=-1)

    if variant == PUBLIC[1]:
        offer_a = P0 >= first[..., 1, None, None]
        offer_b = P1 >= second[..., 1, None, None]
        take_a = P0 >= first[..., 2, None, None]
        take_b = P1 >= second[..., 2, None, None]
    else:
        offer_a = hidden_offer(first, variant)[..., :, None]
        offer_b = hidden_offer(second, variant)[..., None, :]
        take_a = (TOTALS >= first[..., 2, None])[..., :, None]
        take_b = (TOTALS >= second[..., 2, None])[..., None, :]

    first_offer = mass * offer_a
    second_offer = (mass - first_offer) * offer_b
    normal = mass - first_offer - second_offer
    doubled = first_offer * take_b + second_offer * take_a
    return np.stack([p.sum(axis=(-1, -2)) for p in (
        doubled * LOSS, normal * LOSS + second_offer * ~take_a, (normal + doubled) * TIE,
        normal * WIN + first_offer * ~take_b, doubled * WIN,
    )], axis=-1)


def distribution(first, second, variant):
    """Exact focal PMF for either seat with equal probability."""
    direct = seat_distribution(first, second, variant)
    reverse = seat_distribution(second, first, variant)[..., ::-1]
    result = (direct + reverse) / 2
    assert np.allclose(result.sum(axis=-1), 1, rtol=0, atol=TOL)
    assert result.min() >= -TOL
    return result


def exact_cell(pmf):
    dial = {}
    total = np.array([1.])
    for k in range(1, max(KS) + 1):
        total = np.convolve(total, pmf)
        if k in KS:
            neg, pos = total[:2*k].sum(), total[2*k+1:].sum()
            dial[k] = (.5 * (pos - neg), .25 * (pos + neg))
    return dict(rank=float(pmf @ RANK), raw=float(pmf @ RAW),
                seconds=(float(pmf @ RANK**2), float(pmf @ RAW**2)), dial=dial)


def matrix_metrics(matrix, common):
    assert np.max(np.abs(matrix + matrix.T)) <= TOL
    assert np.max(np.abs(np.diag(matrix))) <= TOL
    matrix = (matrix - matrix.T) / 2
    if np.max(np.abs(matrix)) <= TOL:
        matrix.fill(0.)
    fit = common.summarize(matrix, matrix[None], np.arange(len(matrix)))
    fields = ("interaction_share", "kappa_rms", "kappa_max", "hodge_cycle_share", "rating")
    return dict(matrix=matrix.tolist(), **{f: fit[f] for f in fields}, **strategic(matrix))


def signaling(pool, variant):
    params = np.asarray([p[1:] for p in pool])
    offer = hidden_offer(params, variant)
    joint = offer * np.array([race_dist(int(r)) for r in params[:, 0]])
    posterior = {p[0]: float(weights[TOTALS >= 8].sum() / weights.sum())
                 for p, weights in zip(pool, joint) if weights.sum() > 0}
    return dict(delta_sig=float(np.ptp(offer, axis=0).max()),
                posterior_spread=float(np.ptp(list(posterior.values()))) if posterior else None,
                posterior_high_given_double=posterior)


def evaluate(pool, variant, common, check_baseline=False):
    params = np.asarray([p[1:] for p in pool])
    pmfs = distribution(params[:, None], params[None, :], variant)
    np.testing.assert_allclose(pmfs, pmfs.swapaxes(0, 1)[..., ::-1], atol=TOL, rtol=0)
    n = len(pool)
    cells = [[exact_cell(pmf) for pmf in row] for row in pmfs]
    if check_baseline:
        for i, j in product(range(n), repeat=2):
            actual = cells[i][j]
            expected = cube_exact_cell(i, j, variant == PUBLIC[1], ks=KS)
            for field in ("rank", "raw", "seconds"):
                np.testing.assert_allclose(actual[field], expected[field], atol=TOL, rtol=0)
            for k in KS:
                np.testing.assert_allclose(actual["dial"][k], expected["dial"][k], atol=TOL, rtol=0)
    row = dict(policies=pool)
    for objective, value in VALUES.items():
        row[objective] = matrix_metrics(pmfs @ value, common)
    dial = {}
    for k in KS:
        data = np.asarray([[c["dial"][k] for c in row] for row in cells])
        matrix, second = data[..., 0], data[..., 1]
        _, noise = dispersion(matrix, second)
        dial[k] = dict(linear=interaction(common, matrix), probit=interaction(common, probit(matrix, 2)),
                       probit_kappa_rms=matrix_metrics(probit(matrix, 2), common)["kappa_rms"],
                       noise_share=noise)
    row["dial"] = dial
    if variant in HIDDEN:
        row["signaling"] = signaling(pool, variant)
    return row


def best_response(opponents, variant, objective, incumbent=None, conservative=False):
    grid = PUBLIC_GRID if variant in PUBLIC else HIDDEN_GRID
    value = VALUES[objective]
    opponents = np.asarray(opponents)
    scores = (distribution(np.asarray(grid)[:, None], opponents[None, :], variant) @ value).mean(axis=1)
    best = float(scores.max())
    tied = np.flatnonzero(scores >= best - TOL)
    if incumbent in grid:
        index = grid.index(incumbent)
        if scores[index] >= best - TOL:
            return incumbent, float(scores[index]), len(tied)
    index = tied[-1] if conservative else tied[0]
    return grid[index], float(scores[index]), len(tied)


def solve(base, variant, objective, rounds=20):
    pool = list(base)
    history = []
    seen = {tuple(pool)}
    status = "round_limit"
    for round_no in range(1, rounds + 1):
        previous = tuple(pool)
        for i in ADAPTIVE:
            name, *incumbent = pool[i]
            opponents = [p[1:] for j, p in enumerate(pool) if j != i]
            params, value, ties = best_response(opponents, variant, objective, tuple(incumbent))
            pool[i] = (name, *params)
            history.append(dict(round=round_no, policy=name, params=params, value=value, tied=int(ties)))
        if tuple(pool) == previous:
            status = "fixed_point"
            break
        if tuple(pool) in seen:
            status = "cycle"
            break
        seen.add(tuple(pool))
    return pool, dict(converged=status == "fixed_point", status=status,
                      rounds=round_no, history=history)


def run(common):
    always = (6, 2, 2, 0.)
    never = (6, 13, 13, 0.)
    off = seat_distribution(always, always, HIDDEN[0])
    np.testing.assert_allclose(seat_distribution(always, always, HIDDEN[1]),
                               off[[1, 0, 2, 4, 3]], atol=TOL, rtol=0)
    np.testing.assert_allclose(seat_distribution(always, never, HIDDEN[1]),
                               [0, 0, 0, 1, 0], atol=TOL, rtol=0)
    np.testing.assert_allclose(seat_distribution(never, never, HIDDEN[1]), off, atol=TOL, rtol=0)
    results = {}
    for variant in (*PUBLIC, *HIDDEN):
        base = CUBE_POLICIES if variant in PUBLIC else HIDDEN_POLICIES
        rows = {"fixed": evaluate(base, variant, common, check_baseline=variant in PUBLIC)}
        for objective in VALUES:
            pool, solution = solve(base, variant, objective)
            rows[f"iterated_{objective}"] = evaluate(pool, variant, common)
            rows[f"iterated_{objective}"]["optimization"] = solution
            if variant in PUBLIC:
                opponents = [p for p in base if p[0] != "opt_agg"]
                for conservative in ((False, True) if variant == PUBLIC[1] else (False,)):
                    responses = [best_response([p[1:]], variant, objective, conservative=conservative)
                                 for p in opponents]
                    br_pool = [(f"BR({p[0]})", *response[0]) for p, response in zip(opponents, responses)]
                    row = evaluate(br_pool, variant, common)
                    tie_break = "conservative" if conservative else "first_grid_maximum"
                    row["optimization"] = dict(objective=objective, tie_break=tie_break,
                                               target_values=[v for _, v, _ in responses],
                                               tied_counts=[int(n) for _, _, n in responses])
                    suffix = "_conservative" if conservative else ""
                    rows[f"opponent_br_{objective}{suffix}"] = row
                    if variant == PUBLIC[0]:
                        assert len({p[1:] for p in br_pool}) == 1
                        assert row[objective]["G_max"] == row[objective]["kappa_rms"] == 0
        results[variant] = rows
    return results


def markdown(results):
    lines = [
        "# Doubling-cube best-response experiments", "",
        "All cells use exact enumeration with equal seat weights. Rank and raw metrics use their",
        "native payoff units. Probit entries are interaction shares at k = 1, 4, 16, 64.", "",
        "| Game | Pool | Payoff | Interaction | Kappa RMS | Kappa max | Hodge | Eps max | G max | G mean | Probit dial |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    keys = ("interaction_share", "kappa_rms", "kappa_max", "hodge_cycle_share", "eps_max", "G_max", "G_mean")
    for variant, pools in results.items():
        for name, row in pools.items():
            dial = " / ".join(f"{r['probit']:.5g}" for r in row["dial"].values())
            for objective in VALUES:
                vals = " | ".join(f"{row[objective][key]:.6g}" for key in keys)
                lines.append(f"| {variant} | {name} | {objective} | {vals} | {dial if objective == 'rank' else ''} |")
    lines.extend(["", "## Private offers", "",
                  "The posterior uses seat 0's first offer and omits policies that never offer.", "",
                  "| Game | Pool | Delta sig | Posterior high-total spread |",
                  "|---|---|---:|---:|"])
    for variant in HIDDEN:
        for name, row in results[variant].items():
            stats = row["signaling"]
            spread = stats["posterior_spread"]
            spread_text = "—" if spread is None else f"{spread:.6g}"
            lines.append(f"| {variant} | {name} | {stats['delta_sig']:.6g} | {spread_text} |")
    lines.extend(["", "## Best responses", "",
                  "Cube-off thresholds 6 and 7 tie for expected own race total. The grid maximizes head-to-head",
                  "payoff, which gives threshold 7 against every target in the cube-off game.",
                  "Opponent-specific rows compare the first grid maximizer with the conservative",
                  "tie-break (last grid maximizer, favoring higher offer and take thresholds at",
                  "the same reroll cutoff). Private fixed styles offer by total 8, so the honest",
                  "restriction aligns their offers at the cutoff. The private search permits later",
                  "offers and includes never offering (threshold 13, zero bluff).", "",
                  "| Game | Pool | Solver status | Parameters by policy |",
                  "|---|---|---|---|"])
    for variant, pools in results.items():
        for name, row in pools.items():
            if "optimization" in row:
                opt = row["optimization"]
                status = f"{opt['status']} ({opt['rounds']} rounds)" if "status" in opt else "grid maximum"
                params = ", ".join(f"{p[0]}={tuple(p[1:])}" for p in row["policies"])
                lines.append(f"| {variant} | {name} | {status} | {params} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    common = load_common()
    if common is None:
        raise RuntimeError("The shared common.kappa estimator is required.")
    results = run(common)
    args.report.mkdir(parents=True, exist_ok=True)
    summary = dict(results=results, public_grid=PUBLIC_GRID, hidden_grid=HIDDEN_GRID)
    (args.report / "cube_br_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.report / "cube_br_README.md").write_text(markdown(results), encoding="utf-8")
    print("Cube exact baseline, symmetry and regret checks passed.", flush=True)


if __name__ == "__main__":
    main()
