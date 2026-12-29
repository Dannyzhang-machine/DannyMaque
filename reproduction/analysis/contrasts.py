"""Recompute the paired contrasts in Supplements S3, S4 and S6.

Run without arguments on the portable summaries. With the original local
research archive, --refresh rebuilds them from the recorded experiment blocks.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np


PAPER = Path(__file__).resolve().parents[1]
DATA = PAPER / "data_summaries"
INPUTS = Path(__file__).with_name("contrasts.npz")
SEED = 2026112900


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def draws(n):
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=10_000)


def rates(counts):
    # Counts are [eligible decisions, changed safest, changed full choice].
    return 100 * (counts[..., 1:] / counts[..., :1]).mean(axis=-2)


def source_arrays():
    c2 = DATA / "20261129_v2/C2"
    games = []
    for f in sorted((c2 / "parts").glob("*.json")):
        for block in read(f)["game_blocks"]:
            totals = np.zeros((6, 3), dtype=int)
            for (player, model), row in block["rows"]:
                if model == "L1":
                    totals[int(player[1:])-1] = np.asarray(row)[[0, 1, 4]]
            games.append(totals)
    counts = np.stack(games)
    assert counts.shape == (530, 6, 3)
    bootstrap = rates((draws(len(games)) @ counts.reshape(len(games), -1)).reshape(-1, 6, 3))
    ref = read(c2 / "summary.json")["averages"]
    for i, key in enumerate(("safest", "rule")):
        np.testing.assert_allclose(np.quantile(bootstrap[:, i], [.025, .975]),
                                   ref[key]["game_bootstrap_ci95"]["l1_macro_change_pct"])
    # Export six totals and population-level bootstrap rates only.
    values = dict(player_totals=counts.sum(0), reader_bootstrap=bootstrap)

    folder = DATA / "20261129_v2/D1"
    names = read(folder / "summary.json")["names"]
    assert names[-3:] == ["L1", "sp_open", "random"]
    freq = np.empty((10, 10, 200, 4), dtype=np.int8)
    for i, focal in enumerate(names):
        for j, other in enumerate(names):
            blocks = []
            for f in sorted((folder / "parts" / f"{focal}__{other}").glob("*.npz")):
                with np.load(f, allow_pickle=False) as b:
                    np.testing.assert_array_equal(b["seeds"], SEED + 10*len(blocks) + np.arange(10))
                    blocks.append(np.diagonal(b["ranks"], axis1=-2, axis2=-1))
            r = np.concatenate(blocks)
            freq[i, j] = (r[..., None] == np.arange(4)).sum(axis=1)
    values["finish_counts"] = freq
    with np.load(DATA / "20261205_final/F1_matrix_boot.npz", allow_pickle=False) as strong:
        assert names[:7] == strong["names"].tolist()[:7]
        summed = np.rint(4 * strong["V"]).astype(np.int8)
        np.testing.assert_allclose(summed / 4, strong["V"])
        values["strong_rank_sums"] = summed
    games = read(DATA / "20261207_L3_theory_experiments/kuhn_honest_br/kuhn_honest_br_summary.json")
    fee = read(DATA / "20261206_G_story/G2b/report/kuhn4br_rank_fee0.25.json")
    games["fee"] = fee
    for key in ("kuhn4_orig_fixed", "kuhn4_honest_fixed", "kuhn4_orig_br_rank", "kuhn4_honest_br_rank", "fee"):
        values[key] = np.asarray(games[key]["rank"]["matrix"])
    return values


def reader_check(data):
    counts = data["player_totals"]
    assert counts[:, 0].sum() == 62202 and np.all(counts[:, 1] > counts[:, 2])
    changes = rates(counts)
    samples = data["reader_bootstrap"]
    interval = np.quantile(samples[:, 0] - samples[:, 1], [.025, .975])
    gap = changes[0] - changes[1]
    print("Reader change rates, paired gap and interval (pp)", changes, gap, interval)
    np.testing.assert_allclose(np.round([*changes, gap, *interval], 2), [10.19, 3.18, 7.01, 6.69, 7.33])


def errors(m, interaction):
    if interaction:
        # RMS over all ordered row pairs and column pairs, sampled with replacement.
        tmp = m - m.mean(-1, keepdims=True)
        return 2 * (tmp - tmp.mean(-2, keepdims=True)).reshape(*m.shape[:-2], -1)
    ratings = .5 * (m - m.swapaxes(-2, -1)).mean(-1)
    e = m - ratings[..., :, None] + ratings[..., None, :]
    return e[..., ~np.eye(m.shape[-1], dtype=bool)]


def rms(walls, weights, interaction=False):
    n = walls.shape[0]
    walls = walls.copy()
    walls[np.eye(n, dtype=bool)] = 0  # Exchangeable seats give self-play mean zero.
    m = walls.mean(2)
    observed = errors(m, interaction)
    boot = (weights @ walls.reshape(n*n, -1).T).reshape(-1, n, n)
    samples = errors(boot, interaction)
    residual = np.mean(observed**2)
    noise = np.mean((samples - observed)**2)
    corrected = np.sqrt(max(0, residual - noise))
    corrected_draws = np.sqrt(np.maximum(0, np.mean(samples**2, axis=-1) - noise))
    if interaction:
        diff = m[:, None, :] - m[None, :, :]
        brute = np.mean((diff[:, :, :, None] - diff[:, :, None, :])**2)
        np.testing.assert_allclose(residual, brute)
    return np.array([residual**.5, noise**.5, corrected, np.quantile(corrected_draws, .975)]), corrected_draws


def mahjong_checks(data, figures):
    freq = data["finish_counts"].astype(float)
    assert np.all(freq.sum(-1) == 4)
    rank = 1.5 - np.arange(4)
    original = freq @ rank / 4
    strong = data["strong_rank_sums"] / 4.
    np.testing.assert_allclose(original[:7, :7], strong[:7, :7])
    np.testing.assert_allclose(strong.mean(2), figures["matrix"]["outcomes"])
    weights = draws(200) / 200
    print("RMS interaction, noise RMS, corrected RMS and bootstrap upper endpoint")
    for v in (original, original[:9, :9], original[:7, :7], strong):
        print(len(v), rms(v, weights, True)[0])

    residual = np.array([row["residual"] for row in figures["mixed"]])
    np.testing.assert_allclose(residual.sum(1), 0, atol=1e-12)
    leads = np.stack([residual[:, i] - residual[:, j] for i, j in combinations(range(4), 2)])
    np.testing.assert_allclose(np.mean(leads**2), (8/3)*np.mean(residual**2))
    seat = figures["diagnostic_batches"][-1]["noise_corrected_rms"]
    print("Mixed-table lead RMS, raw and corrected", np.mean(leads**2)**.5, np.sqrt(8/3)*seat)
    challenger = next(x for x in figures["challengers"] if "q_g1a" in x["names"])
    names = challenger["names"]
    q, base, target = (names.index(k) for k in ("q_g1a", "pi0", "Clone_Furo"))
    m = np.asarray(challenger["matrix"])
    gain = m[q] - m[base]
    alternatives = np.delete(gain, [q, base, target])
    print("Target gain, mean other gain, difference", gain[target], alternatives.mean(),
          gain[target] - alternatives.mean())

    # Standardize before subsetting, as in S6.5. Subtracting a common
    # placement bonus changes nothing after centering within each match.
    hist = freq[~np.eye(len(freq), dtype=bool)].sum(axis=(0, 1))
    p = hist / hist.sum()
    for n in (9, 7):
        out = []
        for cost in (0, 180):
            v = 70 * rank - cost * (rank == -1.5)
            v -= v.mean()
            scale = np.sqrt(p @ (v - p @ v)**2)
            out.append(rms((freq[:n, :n] @ v) / (4*scale), weights))
        delta = out[1][0][2] - out[0][0][2]
        interval = np.quantile(out[1][1] - out[0][1], [.025, .975])
        print(f"Fourth-place penalty, n={n}  before/after, change, paired interval",
              [o[0][2] for o in out], delta, interval)
        if n == 9:
            np.testing.assert_allclose(np.round([o[0][2] for o in out], 4), [.0178, .0258])


def kuhn_checks(data):
    for key in ("kuhn4_orig_fixed", "kuhn4_honest_fixed", "kuhn4_orig_br_rank", "kuhn4_honest_br_rank", "fee"):
        m = data[key]
        best = m.max(0)
        response = (m >= best - 1e-12).any(axis=1)
        g = (best - m[response]).max()
        i = np.ptp(m[:, None, :] - m[None, :, :], axis=2).max()
        e = errors(m, False)
        assert g <= i + 1e-12 and i <= 4 * np.abs(e).max() + 1e-12
        print(key, "G_max, I_max, RMS", np.round([g, i, np.mean(e**2)**.5], 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.refresh:
        data = source_arrays()
    else:
        with np.load(INPUTS, allow_pickle=False) as saved:
            data = dict(saved)
    reader_check(data)
    mahjong_checks(data, read(PAPER / "figures/journal/measurements.json"))
    kuhn_checks(data)
    if args.refresh:
        np.savez_compressed(INPUTS, **data)
