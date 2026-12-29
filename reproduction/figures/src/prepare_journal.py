"""Rebuild the journal graphics data and audit the contrasts reported in the supplement.

Run without arguments to check the portable, de-identified snapshot. Run with
--refresh to read paper/data_summaries and replace that snapshot. All means
refer to wall blocks, preserving the shared walls across opponents.
"""
import argparse
import json
from pathlib import Path

import numpy as np


PAPER = Path(__file__).resolve().parents[2]
SNAPSHOT = PAPER / "figures" / "journal" / "measurements.json"
DATA = PAPER / "data_summaries"
FIX = DATA / "20261125_fix_sync"
V2 = DATA / "20261129_v2"
E = DATA / "20261204_rules_games"
F = DATA / "20261205_final"
H = DATA / "20261206_H_overnight"
RULES = DATA / "20261207_L3_theory_experiments"
ROSTER = ["it240", "S42", "pi0", "Clone_Furo", "Clone_Menzen", "sp_open"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def setting_data():
    scan = read(V2 / "C3/summary.json")
    grid = scan["grid"]
    arrays, scoring = [], []
    wall_ids = None
    ix = np.arange(4)
    for name in ROSTER:
        key = "it240__" + name
        by_setting, by_score = [], {}
        for setting in grid:
            folder = V2 / "C3/parts" / f"{key}_{setting:+.8g}"
            seeds, ranks, changes = [], [], []
            for block in sorted(folder.glob("*.npz")):
                with np.load(block, allow_pickle=False) as r:
                    seeds.extend(r["seeds"])
                    rank = r["ranks"][:, ix, ix].astype(int)  # zero-based
                    ranks.extend(rank.sum(1))
                    if setting in (0, 4):
                        # Total over the four rotations. No individual logs are exported.
                        bonus = -np.floor((25000 - r["scores"][:, ix, ix]) / 1000)
                        points = r["saint3"][:, ix, ix]
                        np.testing.assert_allclose(points, 135-70*rank-180*(rank == 3)+bonus)
                        changes.append(np.stack([rank == 0, rank == 3, rank, bonus, points],
                                                axis=2).sum(1).astype(int))
            if changes:
                by_score[setting] = np.concatenate(changes)
            if wall_ids is None:
                wall_ids = seeds
                assert len(set(wall_ids)) == len(wall_ids) == 500
            np.testing.assert_array_equal(seeds, wall_ids)
            by_setting.append(ranks)
        m = np.array(by_setting)
        gains = (m[grid.index(0)] - m).mean(1) / 4
        np.testing.assert_allclose(gains, scan["cells"][key]["rank"]["paired_gain"], atol=1e-10)
        arrays.append(m.tolist())
        scoring.append(by_score[4] - by_score[0])
    return dict(grid=grid, names=ROSTER, summed_ranks=arrays,
                rescore_plus4_minus_zero=np.sum(scoring, axis=0).tolist())


def rescore(scan):
    """Within-wall differences, averaged over six opponents and four seats.

    Columns are first and fourth rates (percentage points), mean rank,
    the rounded final-score contribution, and total Saint-3 points.
    """
    values = np.asarray(scan["rescore_plus4_minus_zero"], dtype=float) / (4 * len(scan["names"]))
    values[:, :2] *= 100
    np.testing.assert_allclose(-70*values[:, 2]-1.8*values[:, 1]+values[:, 3],
                               values[:, 4], atol=1e-10)
    n = len(values)
    draws = np.random.default_rng(2026112900).multinomial(n, np.full(n, 1/n), size=10000)
    ci = np.quantile(draws @ values[:, 4] / n, [.025, .975])
    return values.mean(axis=0), ci


def extract():
    out = {}
    band = read(E / "E6a_band_ipw/band_ipw.json")
    dec = read(FIX / "fix_4080/exp3_decisions_summary.json")
    out["threshold"] = {}
    for key in ("below", "inside", "above"):
        z = dec["critical_band_check"][key]
        pair = dec["comparisons"]["band=" + key + "/L1_minus_L0"]["ipw"]
        out["threshold"][key] = dict(
            n=dec["band_counts"][key], share=band["ipw_hajek"][key],
            share_ci=band["ipw_ci95"][key], change=pair["mean"][0],
            push_gain=[1.5 * v[2] for v in [z["mean"], *z["ci95"]]])
    train = read(DATA / "stage1_ppo.json")
    out["training"] = {k: train[k] for k in ("monitoring_rank_and_ci95_half_width",
                       "monitoring_pi0_mean_rank", "paired_gain_and_ci95_half_width", "frozen_iteration")}
    players = ["H%02d" % i for i in range(1, 7)]
    scores = read(FIX / "fix_3090/human_assess/transfer_matrix.json")
    out["people"] = {k: [[scores["test/" + k][m][p]["nll"] for p in players]
                       for m in ["L0", "L1"] + ["L2_" + p for p in players]]
                     for k in ("tenpai", "ron_all")}
    out["replacements"] = read(V2 / "C2/summary.json")["averages"]
    out["scan"] = setting_data()
    with np.load(F / "F1_matrix_boot.npz", allow_pickle=False) as f:
        names, m, v = f["names"].tolist(), f["M"], f["V"]
        np.testing.assert_allclose(m, v.mean(2), atol=1e-9)
        i, j = names.index("it240"), names.index("rl_v1")
        keep = [a for a in range(len(names)) if a not in (i, j)]
        out["same_trio"] = dict(opponents=[names[k] for k in keep],
            wall_gains=(v[i, keep] - v[j, keep]).tolist())
    original = read(F / "summary.json")
    out["matrix"] = dict(names=names, outcomes=m.tolist(),
                         ratings=original["F1"]["rating"], external=original["mortal_family"])
    extended = read(H / "H4_f2_extended/summary.json")
    out["mixed"] = extended["F2_600"]["per_lineup"]
    out["diagnostic_batches"] = [
        {k: b[k] for k in ("walls", "games", "residual_rms", "noise_corrected_rms",
                           "p_rms", "nc_rms_upper95", "residual_max")}
        for b in (original["F2"], extended["F2_new300_disjoint"], extended["F2_600"])]
    out["challengers"] = [{k: m[k] for k in ("names", "matrix", "rating", "target_diagnostic")}
                          for m in read(H / "H3_adversarial_matrix/summary.json").values()]
    kuhn = read(RULES / "kuhn_honest_br/kuhn_honest_br_summary.json")
    fee = read(DATA / "20261206_G_story/G2b/report/kuhn4br_rank_fee0.25.json")
    games = [kuhn["kuhn4_orig_br_rank"], kuhn["kuhn4_honest_br_rank"], fee]
    out["betting"] = [game["rank"]["interaction_share"] for game in games]
    out["betting_rms"] = [game["rank"]["kappa_rms"] for game in games]
    hearts = read(RULES / "hearts_br_rank/hearts_br_summary.json")["results"]
    out["hearts"] = {e: [[x["lam"], x["rank"]["kappa_rms"],
                          x["targeting"]["mean_alpha_slough"], x["optimization"]["status"]]
                         for x in hearts[e].values()] for e in ("full_br", "anchored_br")}
    s = read(E / "E1_scoring/paired_vs_sym.json")["nonrandom9"]
    out["settlement"] = {k: [x["d_nc_vs_sym"], *x["d_nc_ci95"]] for k, x in s.items()}
    e2 = read(E / "E2_luck/summary.json")["results"]
    out["horizon"] = [[int(k)] + [x[scale]["subsets"]["nonrandom9"]["interaction_share"]
                                   for scale in ("linear", "probit")] for k, x in e2.items()]
    bins = read(V2 / "A2/summary.json")
    out["calibration"] = {s: {t: [[b["predicted"], b["observed"]] for b in bins[s][t]["raw"]["bins"]]
                                for t in ("tenpai", "ron")} for s in ("ai", "human")}
    return out


def setting_effects(scan):
    y = np.asarray(scan["summed_ranks"], dtype=float) / -4.
    grid = np.array(scan["grid"])
    y -= y[:, [scan["grid"].index(0)]].copy()
    n = y.shape[2]
    ordered = np.argsort(np.abs(grid), kind="stable")
    rng = np.random.default_rng(20261212)
    out = []
    for _ in range(200):
        for ids in np.split(rng.permutation(n), 5):
            test = y[:, :, ids].mean(2)
            train = y[:, :, np.setdiff1d(np.arange(n), ids)].mean(2)
            own = ordered[train[:, ordered].argmax(1)]
            shared = ordered[train[:, ordered].mean(0).argmax()]
            out.append([test[np.arange(len(y)), own].mean(), test[:, shared].mean()])
    return y.mean(2), np.mean(out, axis=0)


def fit(m, omit=()):
    ii, jj = zip(*[(i, j) for i in range(len(m)) for j in range(len(m))
                   if i != j and (i, j) not in omit])
    x = np.eye(len(m))[list(ii)] - np.eye(len(m))[list(jj)]
    return np.linalg.lstsq(x, m[ii, jj], rcond=None)[0]


def co_seated(d):
    rows = []
    for i, t in enumerate(d["mixed"], 1):
        obs = dict(zip(t["lineup"], t["observed"]))
        if {"it240", "rl_v1"} <= set(obs):
            rows.append([i, obs["it240"] - obs["rl_v1"]])
    return np.array(rows)


def matched(d):
    z = np.array(d["same_trio"]["wall_gains"])
    w = z.shape[1]
    counts = np.random.default_rng(20261213).multinomial(w, np.ones(w) / w, size=10000)
    ci = np.quantile(counts @ z.mean(0) / w, [.025, .975])
    return z.mean(1), z.mean(), ci


def audit(data):
    a = data["threshold"]
    assert sum(x["n"] for x in a.values()) == 768
    np.testing.assert_allclose(sum(x["share"] for x in a.values()), 1)
    print("Attack, band and defense:", [(x['share'], x['change'], x['push_gain'][0]) for x in a.values()])
    for name, values in data["people"].items():
        arr = np.array(values)
        ratio = (arr[0] - arr[1]).mean() / (arr[0] - np.diag(arr[2:])).mean()
        print(name, "share, anonymous mean, own mean:", ratio, arr[1].mean(), np.diag(arr[2:]).mean())
        if name == "tenpai":
            assert round(100 * ratio, 1) == 93.7
    gains, test = setting_effects(data["scan"])
    print("Tuning in sample (relative to zero):", gains.max(1).mean())
    print("Held-out gains, separate / shared; contrast:", test, test[0] - test[1])
    effect, interval = rescore(data["scan"])
    np.testing.assert_allclose(effect, [-.81666667, -.78333333, .00358333, -.06258333, 1.09658333],
                               atol=1e-8)
    np.testing.assert_allclose(interval, [-.9470125, 3.16262917], atol=1e-8)
    print("Rescoring +4 vs 0 (first, fourth, rank, score, Saint-3); points CI:", effect, interval)
    print("Kuhn residual RMS: original, eligibility, fee:", data["betting_rms"])
    np.testing.assert_equal(np.round(data["betting_rms"], 3), [.367, .194, .425])
    c = data["matrix"]
    np.testing.assert_allclose(fit(np.array(c["outcomes"])), [c["ratings"][i] for i in c["names"]], atol=1e-12)
    for row in data["mixed"]:
        s = np.array([c["ratings"][p] for p in row["lineup"]])
        np.testing.assert_allclose(row["predicted"], (4*s - s.sum()) / 3, atol=1e-12)
    actual = np.array([m["observed"] for m in data["mixed"]])
    err = np.array([m["residual"] for m in data["mixed"]])
    np.testing.assert_allclose(np.mean(err**2)**.5, data["diagnostic_batches"][-1]["residual_rms"])
    print("Neutral / fitted raw RMS:", np.mean(actual**2)**.5, np.mean(err**2)**.5)
    together = co_seated(data)[:, 1]
    assert len(together) == 11 and sum(together > 0) == 10
    print("Shared tables, mean:", together.mean())
    print("Common trios, gains, mean, paired 95% interval:", matched(data))
    for q in data["challengers"]:
        names = q["names"]
        u = names.index(q["target_diagnostic"]["target"])
        v = len(names) - 1
        m = np.array(q["matrix"])
        s = fit(m, {(u, v), (v, u)})
        print(names[v], "actual / prediction omitting this pair:", m[v, u], s[v] - s[u])
        if names[v] == "q_g1a":
            base = names.index("pi0")
            other = [i for i in range(v) if i not in (base, u)]
            print("target vs. other gains:", m[v, u]-m[base, u], (m[v, other]-m[base, other]).mean())
    for name, rows in data["hearts"].items():
        ends = {row[0]: row[1] for row in rows}
        print(name, "fractional decrease at cost 2:", 1-ends[2.]/ends[0.])


if __name__ == "__main__":
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--refresh", action="store_true")
    args = opts.parse_args()
    data = extract() if args.refresh else read(SNAPSHOT)
    audit(data)
    if args.refresh:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
