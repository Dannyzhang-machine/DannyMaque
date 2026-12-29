"""Exp 5: Skill-vs-luck distinguishability curves, Chebyshev lower bounds, and k_80/k_95 thresholds.

Modes:
- mixed:   36,000-game 6-model mixed tournament archive (.zip or directory)
- paired:  32,000-game paired S42 evaluation JSON pair
- tables:  Exp 1 / Exp 3 / Exp 4 rotated common-wall arena folder
- compare: Combine multiple luck JSON files into one multi-tier master table & figure
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import zipfile
from pathlib import Path
from statistics import NormalDist

import numpy as np
from common import interval, read, save
from tables import games


def mixed(path: Path, a: str, b: str) -> np.ndarray:
    z = zipfile.ZipFile(path) if path.is_file() else None
    try:
        if z:
            [m] = [n for n in z.namelist() if n.endswith("/manifest.json") and "/tournament" in n]
            root = m.rsplit("/", 1)[0]
            def fetch(n):
                return json.loads(z.read(f"{root}/{n}"))
        else:
            def fetch(n):
                return read(path / n)
        manifest = fetch("manifest.json")
        names = list(manifest["models"])
        ia, ib = names.index(a), names.index(b)
        lineups = list(itertools.combinations(range(len(names)), 4))
        walls = []
        for seed in range(manifest["seeds"]):
            options = []
            for j, team in enumerate(lineups):
                if ia not in team or ib not in team:
                    continue
                d = fetch(f"parts/{seed * len(lineups) + j:06d}.json")
                expected = list(itertools.permutations(team))
                if (d["seed_index"], d["table_index"]) != (seed, j) or list(map(tuple, d["seats"])) != expected or len(d["games"]) != 24:
                    raise ValueError("Unbalanced tournament part")
                diffs = []
                for seats, (_, ranks) in zip(expected, d["games"]):
                    if sorted(ranks) != list(range(4)):
                        raise ValueError("Invalid ranks")
                    # Positive means `a` has a better (numerically smaller) rank than `b`.
                    diffs.append(ranks[seats.index(ib)] - ranks[seats.index(ia)])
                options.append(diffs)
            walls.append(options)
        return np.asarray(walls, dtype=np.float64)
    finally:
        if z:
            z.close()


def _k_threshold(d: float, sd: float, cost: int, target_prob: float, kind: str) -> int | None:
    """Minimum total hanchans k to achieve target_prob lead probability."""
    if d <= 0:
        return None
    if sd == 0:
        return cost
    if kind == "normal":
        z = NormalDist().inv_cdf(target_prob)
        n = math.ceil((z * sd / d) ** 2)
    elif kind == "chebyshev":
        n = math.ceil((sd ** 2) / ((1.0 - target_prob) * d * d))
    else:
        raise ValueError(kind)
    return int(max(1, n) * cost)


def curves(values, cost: int, ks: list[int], rng: np.random.Generator, trials: int,
           weights=None, *, block_samples=None) -> dict:
    v = np.asarray(values, dtype=np.float64).ravel()
    d = float(np.average(v, weights=weights))
    sd = float(np.sqrt(np.average((v - d) ** 2, weights=weights)))

    # Propagate uncertainty in (d, sd) via block bootstrap when independent blocks are provided.
    boot_ds = None
    if block_samples is not None and len(block_samples) >= 2:
        bs = np.asarray(block_samples, dtype=np.float64)
        idx = rng.integers(len(bs), size=(400, len(bs)))
        b_d = bs[idx].mean(axis=1)
        b_sd = bs[idx].std(axis=1, ddof=1)
        boot_ds = (b_d, b_sd)

    rows = []
    for k in ks:
        if k % cost:
            continue
        n = k // cost
        wins = ties = 0
        for start in range(0, trials, 128):
            sz = min(128, trials - start)
            draws = rng.choice(v, (sz, n), p=weights).sum(axis=1)
            wins += int((draws > 1e-10).sum())
            ties += int((np.abs(draws) <= 1e-10).sum())
        normal = NormalDist().cdf(np.sqrt(n) * d / sd) if sd else float(d > 0)
        cheb = max(0.0, 1.0 - sd ** 2 / (n * d * d)) if d > 0 else 0.0
        normal_ci = None
        if boot_ds is not None:
            b_d, b_sd = boot_ds
            b_norm = [NormalDist().cdf(np.sqrt(n) * bd / bsd) if bsd > 0 else float(bd > 0) for bd, bsd in zip(b_d, b_sd)]
            normal_ci = np.quantile(b_norm, [0.025, 0.975]).tolist()
        rows.append(dict(
            hanchans=k,
            blocks=n,
            p_lead=wins / trials,
            p_tie=ties / trials,
            normal=normal,
            normal_ci95=normal_ci,
            chebyshev_lower=cheb,
        ))

    thresholds = {
        f"k_{int(p * 100)}": dict(
            normal=_k_threshold(d, sd, cost, p, "normal"),
            chebyshev=_k_threshold(d, sd, cost, p, "chebyshev"),
        )
        for p in (0.50, 0.80, 0.90, 0.95)
    }
    return dict(block_cost=cost, d=d, sigma=sd, thresholds=thresholds, curve=rows)


def _plot_single(out_path: Path, title: str, formats: dict):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for name, res in formats.items():
            rows = res["curve"]
            if not rows:
                continue
            xs = [r["hanchans"] for r in rows]
            ax.plot(xs, [r["p_lead"] for r in rows], "-", label=f"{name} empirical")
            ax.plot(xs, [r["normal"] for r in rows], "--", label=f"{name} normal")
            ax.plot(xs, [r["chebyshev_lower"] for r in rows], ":", label=f"{name} Chebyshev")
            if rows[0].get("normal_ci95") is not None:
                lo = [r["normal_ci95"][0] for r in rows]
                hi = [r["normal_ci95"][1] for r in rows]
                ax.fill_between(xs, lo, hi, alpha=0.15)
        ax.axhline(0.80, color="gray", linestyle="-.", linewidth=0.7)
        ax.axhline(0.95, color="gray", linestyle="-.", linewidth=0.7)
        ax.set(xscale="log", xlabel="Total hanchans played", ylabel="P(stronger leads)", ylim=(0, 1.02), title=title)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_path.with_suffix(".png"), dpi=180)
        plt.close(fig)
    except Exception:
        pass


def run_compare(args):
    """Combine multiple luck JSON summaries into one multi-tier comparison table and figure."""
    tiers = {}
    for spec in args.inputs:
        label, raw_path = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        tiers[label] = read(raw_path)
    save(args.out, dict(tiers=tiers))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for ax, pref in zip(axes, (("ordinary", "unpaired_separate_games", "paired_single_seat"),
                                   ("duplicate", "paired_aggregated"))):
            for label, data in tiers.items():
                fmts = data["formats"]
                key = next((k for k in pref if k in fmts), None)
                if key is None:
                    continue
                rows = fmts[key]["curve"]
                if not rows:
                    continue
                xs = [r["hanchans"] for r in rows]
                ax.plot(xs, [r["p_lead"] for r in rows], "-", label=f"{label} (d={fmts[key]['d']:.4f})")
                ax.plot(xs, [r["chebyshev_lower"] for r in rows], ":", alpha=0.7)
            ax.axhline(0.80, color="gray", linestyle="-.", linewidth=0.7)
            ax.axhline(0.95, color="gray", linestyle="-.", linewidth=0.7)
            ax.set(xscale="log", xlabel="Total hanchans played", ylim=(0, 1.02),
                   title="Ordinary format" if pref[0] == "ordinary" else "Duplicate format")
            ax.legend(fontsize=7)
        axes[0].set_ylabel("Probability stronger player leads")
        fig.tight_layout()
        fig.savefig(args.out.with_suffix(".png"), dpi=180)
        plt.close(fig)
    except Exception:
        pass


def run(a):
    if a.mode == "compare":
        run_compare(a)
        return
    rng = np.random.default_rng(a.seed)
    ks = sorted(set(a.k))
    if min(ks) < 1 or a.trials < 1:
        raise ValueError("Positive simulation budget required")
    weights = {}
    block_samples = {}
    if a.mode == "mixed":
        x = mixed(a.source, a.a, a.b)
        data = {"ordinary": (x, 1), "duplicate": (x.mean(axis=2), x.shape[2])}
        wall_means = x.mean(axis=(1, 2))
        block_samples["duplicate"] = x.mean(axis=2).ravel()
    elif a.mode == "tables":
        pairs = {}
        for g in games(a.source):
            key = (g["seed"], g["rotation"])
            pairs.setdefault(key, {})[g["arm"]] = g["ranks"][(-g["rotation"]) % 4] + 1
        x = np.asarray([[pairs[s, r][a.b] - pairs[s, r][a.a] for r in range(4)] for s in sorted({s for s, _ in pairs})])
        data = {"paired_single_seat": (x, 2), "duplicate": (x.mean(axis=1), 8)}
        wall_means = x.mean(axis=1)
        block_samples["duplicate"] = wall_means
    else:
        first, second = read(a.source), read(Path(a.b))
        for k in ("block", "seed_start", "n_seeds", "games", "champion"):
            if first[k] != second[k]:
                raise ValueError(f"Unmatched paired field {k}")
        if len(first["blocks"]) != len(second["blocks"]) or len(first["blocks"]) * first["block"] != first["n_seeds"]:
            raise ValueError("Partial blocks require individual game records")
        wall_means = np.asarray(second["blocks"], dtype=np.float64) - np.asarray(first["blocks"], dtype=np.float64)
        cost = first["block"] * 4 * 2
        independent = (np.arange(4)[None, :] - np.arange(4)[:, None]).ravel()
        weights["unpaired_separate_games"] = np.outer(first["rank_rate"], second["rank_rate"]).ravel()
        data = {"unpaired_separate_games": (independent, 2), "paired_aggregated": (wall_means, cost)}
        block_samples["paired_aggregated"] = wall_means

    result = {
        k: curves(v, cost, ks, rng, a.trials, weights.get(k), block_samples=block_samples.get(k))
        for k, (v, cost) in data.items()
    }
    payload = dict(
        lead_of=a.a,
        against=a.b,
        seed=a.seed,
        trials=a.trials,
        edge_block_ci=interval(wall_means),
        formats=result,
    )
    save(a.out, payload)
    _plot_single(a.out, f"{a.a} vs {a.b}", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("mixed", "paired", "tables"):
        pm = sub.add_parser(mode)
        pm.add_argument("source", type=Path)
        pm.add_argument("a")
        pm.add_argument("b")
        pm.add_argument("out", type=Path)
        pm.add_argument("--k", nargs="+", type=int, default=[1, 8, 24, 48, 96, 192, 200, 384, 600, 1200, 2400, 4800])
        pm.add_argument("--seed", type=int, default=1927)
        pm.add_argument("--trials", type=int, default=5000)

    pc = sub.add_parser("compare")
    pc.add_argument("out", type=Path)
    pc.add_argument("inputs", nargs="+", help="label=path.json entries")
    run(p.parse_args())
