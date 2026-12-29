"""H1 runner: unit checks + exact/MC E4-protocol evaluation for:
  - cube2_off / cube2_on (exact 2-player Dice Race with/without Doubling Cube)
  - hearts4_notarget / hearts4_cheap / hearts4_costly (4-player Mini-Hearts,
    identical 8-policy pool across all three P2 single-rule variants)
Outputs E4-compatible JSON summaries and a markdown table.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from analyze_e4 import metrics
from h1_games import CUBE_NAMES, H1_GAMES, HEARTS_NAMES, cube_exact_cell, hearts_cell
from protocol import KS, dispersion, observed, probit
from shared_stats import interaction, load_common, paired_boot

SEED = 20261206


def run_checks():
    # 1. Cube checks: zero-sum symmetry on diagonal and anti-symmetry off-diagonal
    for cube_on in (False, True):
        n = len(CUBE_NAMES)
        for i in range(n):
            d = cube_exact_cell(i, i, cube_on)
            assert abs(d["rank"]) < 1e-12 and abs(d["raw"]) < 1e-12, f"non-zero diag {cube_on} {i}"
        for i in range(n):
            for j in range(i + 1, n):
                a = cube_exact_cell(i, j, cube_on)
                b = cube_exact_cell(j, i, cube_on)
                assert abs(a["rank"] + b["rank"]) < 1e-12
                assert abs(a["raw"] + b["raw"]) < 1e-12
    # 2. Hearts checks: each hand sums to -10 (normal) or -30 (shoot-the-moon), so
    #    2 hands sum to {-20, -40, -60}; costly adds non-positive slough_cost <= 0.
    s_no = hearts_cell(0, 1, 50, SEED, "notarget")
    s_ch = hearts_cell(0, 1, 50, SEED, "cheap")
    s_co = hearts_cell(0, 1, 50, SEED, "costly")
    assert np.all(np.isin(s_no.sum(-1), (-20, -40, -60))), "notarget penalty conservation failed"
    assert np.all(np.isin(s_ch.sum(-1), (-20, -40, -60))), "cheap penalty conservation failed"
    assert np.all(s_co.sum(-1) <= -20), "costly penalty bound failed"
    assert np.any(~np.isin(s_co.sum(-1), (-20, -40, -60))), "costly never triggered slough penalty!"
    s_ch_dump = hearts_cell(1, 1, 100, SEED, "cheap")
    s_co_dump = hearts_cell(1, 1, 100, SEED, "costly")
    assert (-s_co_dump.sum(-1)).mean() > (-s_ch_dump.sum(-1)).mean()
    # Diagonal symmetry check (focal mean over 4 rotations == 0 for identical policies!)
    rk0, raw0, _, _ = observed({"scores": hearts_cell(1, 1, 100, SEED, "cheap")})
    assert abs(rk0.mean()) < 1e-12 and abs(raw0.mean()) < 1e-12
    print("[H1 checks] all cube & hearts invariants passed", flush=True)


def _worker(job):
    game, i, j, reps, seed = job
    t0 = time.monotonic()
    if game.startswith("cube2_"):
        d = cube_exact_cell(i, j, game == "cube2_on", ks=KS)
        return (i, j, np.array([d["rank"]]), np.array([d["raw"]]),
                d["seconds"], d["dial"], time.monotonic() - t0)
    mode = game.split("_", 1)[1]
    scores = hearts_cell(i, j, reps, seed, mode)
    rk, raw, mom, dials = observed({"scores": scores})
    return (i, j, rk, raw, mom, dials, time.monotonic() - t0)


def eval_game(game, reps_override, procs, common, bootstrap):
    seats, names, default_reps = H1_GAMES[game]
    reps = 0 if default_reps == 0 else (reps_override or default_reps)
    exact = (reps == 0)
    n = len(names)
    jobs = [(game, i, j, reps, SEED) for i in range(n) for j in range(n)]
    rank = np.empty((n, n, 1 if exact else reps), dtype=np.float64)
    raw = np.empty((n, n, 1 if exact else reps), dtype=np.float64)
    moments = np.empty((2, n, n), dtype=np.float64)
    dial = {k: np.empty((2, n, n), dtype=np.float64) for k in KS}
    elapsed = 0.0
    if procs > 1 and not exact:
        with mp.Pool(procs) as pool:
            res = list(pool.imap_unordered(_worker, jobs))
    else:
        res = [_worker(jb) for jb in jobs]
    for i, j, rk, rw, mom, d, dt in res:
        rank[i, j] = rk
        raw[i, j] = rw
        moments[:, i, j] = mom
        for k in KS:
            dial[k][:, i, j] = d[k]
        elapsed += dt

    raw_sigma, _ = dispersion(raw.mean(-1), moments[1])
    raw_std = raw / raw_sigma
    rank_boot = raw_boot = None
    if common and not exact:
        rank_boot, raw_boot = paired_boot(common, rank, raw_std, bootstrap)
    row = dict(
        method="exact" if exact else "MC",
        n_rep=None if exact else reps,
        seats=seats,
        seed=None if exact else SEED,
        policies=list(names),
        single_core_cell_cpu_seconds=elapsed,
        raw_score_sigma=raw_sigma,
        rank=metrics(rank, moments[0], common, rank_boot),
        raw_standardized=metrics(raw_std, moments[1] / raw_sigma ** 2, common, raw_boot),
        dial={},
    )
    for k in KS:
        mat, sec = dial[k]
        _, noise = dispersion(mat, sec)
        lin = interaction(common, mat) if common else None
        pro = interaction(common, probit(mat, seats)) if common else None
        row["dial"][str(k)] = dict(
            groups=None if exact else reps // k,
            linear=lin,
            probit=pro,
            noise_share=noise,
            rank_matrix=mat.tolist(),
        )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", nargs="+", default=list(H1_GAMES), choices=list(H1_GAMES))
    p.add_argument("--reps", type=int, default=0, help="Override MC reps (0 = default 10000)")
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()

    run_checks()
    common = load_common()
    a.report.mkdir(parents=True, exist_ok=True)
    summary = {}
    lines = [
        "# H1 单规则小游戏消融（加倍骰 & 极简四人红心大战）",
        "",
        "完全复用 E4/G2 协议与 `common.kappa` 估计量。所有变体在**同一策略池**上只改一条规则，无池子混淆。",
        "",
        "| 游戏 | 收益 | rep | 交互占比 [95%] | 绝对 $\\kappa_{\\mathrm{rms}}$ | $\\kappa_{\\max}$ | Hodge 循环占比 | 评分极差/SD | probit $k=1\\to4\\to16\\to64$ |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for g in a.games:
        t0 = time.monotonic()
        row = eval_game(g, a.reps, a.procs, common, a.bootstrap)
        summary[g] = row
        (a.report / f"{g}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        r = row["rank"]
        rw = row["raw_standardized"]
        ci = r.get("interaction_share_ci95")
        ci_s = f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "（精确）"
        pr = " → ".join(f"{row['dial'][str(k)]['probit']:.3f}" for k in KS)
        lines.append(
            f"| `{g}` | rank | {row['n_rep'] or 'exact'} | **{r['interaction_share']:.4f}**{ci_s} | "
            f"**{r['kappa_rms']:.4f}** | {r['kappa_max']:.4f} | {r['hodge_cycle_share']:.4f} | "
            f"{r['rating_spread/sigma_single']:.3f} | {pr} |"
        )
        lines.append(
            f"| `{g}` | raw_std | {row['n_rep'] or 'exact'} | {rw['interaction_share']:.4f} | "
            f"{rw['kappa_rms']:.4f} | {rw['kappa_max']:.4f} | {rw['hodge_cycle_share']:.4f} | "
            f"{rw['rating_spread/sigma_single']:.3f} | — |"
        )
        print(f"[{g}] done in {time.monotonic()-t0:.1f}s | rank share={r['interaction_share']:.4f} "
              f"kappa_rms={r['kappa_rms']:.4f} hodge={r['hodge_cycle_share']:.4f} "
              f"raw share={rw['interaction_share']:.4f} kappa_rms={rw['kappa_rms']:.4f}", flush=True)
        # Also print policy ratings so incentive selection is directly visible!
        pairs = ", ".join(f"{nm}:{rt:+.3f}" for nm, rt in zip(row["policies"], r["rating"]))
        print(f"    ratings: {pairs}", flush=True)
    (a.report / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
