"""E3 directed rank matrices, common-wall paired contrasts, and style rates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from e3_layout import (BLOCK, D1, D1_BLOCK, NAMES, REPORT, RESULTS, SEED, V3, VARIANTS,
                       WALLS, focal, read_span)

# Import the shared estimator by filename on its own import path. The v2
# settings also exposes explanation/common.py, a different module named common.
sys.path.insert(0, str(V3 / "common"))
import kappa

BOOT = 10_000
IDX = list(range(len(NAMES)))
OFF = ~np.eye(len(NAMES), dtype=bool)
FIELDS = ("ranks", "hands", "style", "style_keys")
COUNTERS = ("horas", "houjuus", "fuuros", "riichis")
RATES = ("win_rate", "deal_in_rate", "open_rate", "riichi_rate")


def read_cells(source, block):
    if source.is_file():
        with np.load(source, allow_pickle=False) as packed:
            if not np.array_equal(packed["seeds"][:WALLS], SEED + np.arange(WALLS)):
                raise ValueError(f"Wrong D1 wall order in {source}")
            names = packed["names"].tolist()
            arrays = {key: packed[key] for key in FIELDS}
        for i, base in enumerate(NAMES):
            for j, opp in enumerate(NAMES):
                a, b = names.index(base), names.index(opp)
                yield i, j, {key: arr if key == "style_keys" else arr[a, b, :WALLS]
                             for key, arr in arrays.items()}
    else:
        for i, base in enumerate(NAMES):
            for j, opp in enumerate(NAMES):
                yield i, j, read_span(source, base, opp, 0, WALLS, block, FIELDS)


def measure(source, block, weights):
    values = np.empty((len(NAMES), len(NAMES), WALLS))
    counts = np.zeros((len(NAMES), len(COUNTERS)), dtype=np.int64)
    seat_hands = np.zeros(len(NAMES), dtype=np.int64)
    for i, j, cell in read_cells(source, block):
        ranks, hands = cell["ranks"], cell["hands"]
        keys = cell["style_keys"].tolist()
        style = cell["style"]
        if (ranks.shape != (WALLS, 4, 4) or hands.shape != (WALLS, 4)
                or style.shape != (*ranks.shape, len(keys))
                or not np.all(np.sort(ranks, axis=-1) == np.arange(4)) or np.any(hands <= 0)):
            raise ValueError(f"Invalid ranks, hands or style in {source}: {NAMES[i]}__{NAMES[j]}")
        values[i, j] = 2.5 - (focal(ranks) + 1).mean(axis=1)
        stats = style[..., [keys.index(key) for key in COUNTERS]]
        # Count each real seat-hand once, including all four seats in self-play.
        if i == j:
            counts[i] += stats[:, 0].sum(axis=(0, 1))
            seat_hands[i] += 4 * hands[:, 0].sum()
        else:
            base_counts = focal(stats).sum(axis=(0, 1))
            counts[i] += base_counts
            counts[j] += stats.sum(axis=(0, 1, 2)) - base_counts
            seat_hands[i] += hands.sum()
            seat_hands[j] += 3 * hands.sum()

    m, b = kappa.wall_matrices(values, weights)
    result = kappa.summarize(m, b, IDX)  # includes hodge_cycle_share
    result["matrix"] = m.tolist()
    result["style"] = {
        name: {"seat_hands": int(seat_hands[i]), "counts": dict(zip(COUNTERS, counts[i].tolist())),
               **dict(zip(RATES, (counts[i] / seat_hands[i]).tolist()))}
        for i, name in enumerate(NAMES)
    }
    return result, m, b


def shares(m):
    # kappa.summarize defines share as residual SS / centered off-diagonal SS.
    rms, _ = kappa.fit(m, IDX)
    variance = np.var(m[..., OFF], axis=-1)
    return np.divide(rms**2, variance, out=np.zeros_like(variance), where=variance > 0)


def ci(samples):
    return np.moveaxis(np.quantile(samples, [.025, .975], axis=0), 0, -1).tolist()


def other_five(m):
    return (m.sum(axis=-1) - m.diagonal(axis1=-2, axis2=-1)) / (len(NAMES) - 1)


def paired(a, baseline):
    m, b = a
    ref, draws = baseline
    difference, boot = m - ref, b - draws
    return dict(cell_difference=difference.tolist(), cell_ci95=ci(boot),
                interaction_share_difference=float(shares(m) - shares(ref)),
                interaction_share_ci95=ci(shares(b) - shares(draws)),
                mean_rho_difference=other_five(difference).tolist(),
                mean_rho_ci95=ci(other_five(boot)))


def table(report):
    rows = ["# E3 规则变体", "", "六个策略，100 个共同牌山。ρ 越大表示焦点策略平均顺位越好。", "",
            "| 规则 | 交互占比 | κ RMS | p RMS | 噪声修正 RMS | 修正上界 | 评分极差 | Hodge 循环占比 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    metrics = ("interaction_share", "kappa_rms", "p_rms", "noise_corrected_rms", "nc_rms_upper95",
               "rating_spread", "hodge_cycle_share")
    for name, result in report["variants"].items():
        rows.append("| " + name + " | " + " | ".join(f"{result[k]:.5f}" for k in metrics) + " |")
    rows += ["", "## 评分与每局风格", "",
             "| 规则 | 策略 | 评分 | 座位局数 | 和牌率 | 放铳率 | 副露率 | 立直率 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in report["variants"].items():
        for i, strategy in enumerate(NAMES):
            style = result["style"][strategy]
            rates = " | ".join(f"{style[k]:.2%}" for k in RATES)
            rows.append(f"| {name} | {strategy} | {result['rating'][i]:.5f} | {style['seat_hands']} | {rates} |")
    for name, delta in report["paired_vs_standard"].items():
        lo, hi = delta["interaction_share_ci95"]
        rows += ["", f"## {name} − standard", "",
                 f"交互占比差 {delta['interaction_share_difference']:+.5f}，95% 区间 [{lo:+.5f}, {hi:+.5f}]。",
                 "", "| 焦点策略 | 对其他五个对手的平均 ρ 差 | 配对 95% 区间 |", "|---|---:|---:|"]
        for strategy, diff, (lo, hi) in zip(NAMES, delta["mean_rho_difference"], delta["mean_rho_ci95"]):
            rows.append(f"| {strategy} | {diff:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
        rows += ["", "每格 ρ 差及其配对 95% 区间，行是焦点策略。", "",
                 "| 焦点 ＼ 对手 | " + " | ".join(NAMES) + " |", "|---|" + "---:|" * len(NAMES)]
        for strategy, diffs, cis in zip(NAMES, delta["cell_difference"], delta["cell_ci95"]):
            cells = [f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]" for v, (lo, hi) in zip(diffs, cis)]
            rows.append("| " + strategy + " | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def heatmap(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [name for name in VARIANTS if name in results] or ["D1_standard"]
    columns = min(2, len(names))
    fig, axes = plt.subplots((len(names) + columns - 1) // columns, columns, squeeze=False,
                             figsize=(6 * columns, 5 * ((len(names) + columns - 1) // columns)),
                             layout="constrained")
    limit = max(np.abs(results[n]["matrix"]).max() for n in names) or 1
    for ax, name in zip(axes.flat, names):
        m = np.asarray(results[name]["matrix"])
        im = ax.imshow(m, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set(title=name, xlabel="Opponent (three seats)", ylabel="Focal strategy")
        ax.set_xticks(IDX, NAMES, rotation=35, ha="right")
        ax.set_yticks(IDX, NAMES)
        for i in IDX:
            for j in IDX:
                ax.text(j, i, f"{m[i,j]:.2f}", ha="center", va="center",
                        color="white" if abs(m[i,j]) > .6 * limit else "black")
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    fig.colorbar(im, ax=list(axes.flat)[:len(names)], shrink=.85, label="Focal mean rank utility (ρ)")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(args):
    names = args.variants
    if names is None:
        # A started variant must be complete to enter the comparison.
        names = ["D1_standard", *(v for v in VARIANTS if (args.e3 / v / "parts").exists())]
    weights = kappa.wall_weights(WALLS, boot=BOOT)
    report = dict(names=list(NAMES), walls=WALLS, first_seed=SEED, bootstrap=BOOT,
                  variants={}, paired_vs_standard={})
    matrices = {}
    for name in dict.fromkeys(names):
        source = args.d1 if name == "D1_standard" else args.e3 / name / "parts"
        block = D1_BLOCK if name == "D1_standard" else BLOCK
        result, m, b = measure(source, block, weights)
        report["variants"][name] = result
        matrices[name] = (m, b)
        print(f"{name}: kappa_rms={result['kappa_rms']:.8f}", flush=True)
    # The patched engine reproduces D1 bit for bit under default rules, so D1 can stand in for standard.
    base = "standard" if "standard" in matrices else "D1_standard" if "D1_standard" in matrices else None
    if base:
        for name in matrices:
            if name != base:
                report["paired_vs_standard"][name] = paired(matrices[name], matrices[base])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False,
                                                      indent=2) + "\n", encoding="utf8")
    (args.out / "table.md").write_text(table(report), encoding="utf8")
    heatmap(report["variants"], args.out / "e3_matrices.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--e3", type=Path, default=RESULTS)
    parser.add_argument("--d1", type=Path, default=D1, help="D1 parts directory or packed D1_all.npz")
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--variants", nargs="+", choices=("D1_standard", *VARIANTS))
    main(parser.parse_args())
