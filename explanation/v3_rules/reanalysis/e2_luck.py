"""Pool D1 walls, rerank the four seats and fit linear and probit matrices."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from d1_data import D1, N_WALLS, kappa, np, read_d1, subsets
from scipy.special import ndtri
from reporting import it240_metrics, output_dir, plotting

KS = (1, 2, 4, 5, 8, 10, 20, 25, 40, 50)
PARTITIONS = 20
PARTITION_SEED = 2026120401
BOOT_SEED = 2026120402
CLIP = 1e-4


def margins_by_wall(scores):
    # For average ranks, utility equals half the sum of the three pairwise signs.
    # Subtracting the seat scores commutes with adding games within a group.
    rotations = []
    for r in range(4):
        s = scores[..., r, :].astype(np.int64)
        rotations.append(s[..., r, None] - s[..., [j for j in range(4) if j != r]])
    margins = np.stack(rotations, axis=-2)
    dtype = np.int32 if np.max(np.abs(margins)) * N_WALLS <= np.iinfo(np.int32).max // 2 else np.int64
    return np.ascontiguousarray(np.moveaxis(margins, 2, 0), dtype=dtype)


def grouped_matrices(margins, order):
    prefix = np.empty((1 + len(order), *margins.shape[1:]), dtype=margins.dtype)
    prefix[0] = 0
    np.cumsum(margins[order], axis=0, dtype=margins.dtype, out=prefix[1:])
    for k in KS[1:]:
        sums = np.diff(prefix[::k], axis=0)
        yield k, np.sign(sums).sum(axis=(0, 3, 4)) / (2 * 4 * (len(order) // k))


def linked(matrix):
    return ndtri(np.clip((matrix + 1.5) / 3, CLIP, 1 - CLIP))


def scale_results(m, b, names, groups):
    out = {}
    for scale, observed, boot in (("linear", m, b), ("probit", linked(m), linked(b))):
        metrics = {}
        for group, idx in groups.items():
            stats = kappa.summarize(observed, boot, idx)
            stats["it240"] = it240_metrics(observed, boot, names, idx)
            cells = observed[np.ix_(idx, idx)][~np.eye(len(idx), dtype=bool)]
            stats["n_clipped_cells"] = int((np.abs(cells) >= ndtri(1-CLIP) - 1e-10).sum()) if scale == "probit" else 0
            metrics[group] = stats
        out[scale] = dict(matrix=observed.tolist(), subsets=metrics,
                          it240_vs_S42=float(observed[names.index("it240"), names.index("S42")]))
    return out


def compute(source, boot_count, start):
    names, data = read_d1(source, ("scores", "ranks"))
    groups = subsets(names)
    margins = margins_by_wall(data["scores"])
    recorded = 1.5 - data["ranks"].diagonal(axis1=-2, axis2=-1).mean(axis=-1)
    midrank = np.sign(margins).sum(axis=(-1, -2)).transpose(1, 2, 0) / 8
    shape = recorded.shape[:2]
    m = {k: np.zeros(shape) for k in KS}
    m[1] = recorded.mean(axis=-1)
    partitions = np.random.default_rng(PARTITION_SEED)
    for _ in range(PARTITIONS):
        order = partitions.permutation(N_WALLS)
        for k, values in grouped_matrices(margins, order):
            m[k] += values / PARTITIONS
    for k in KS[1:]:
        np.clip(m[k], -1.5, 1.5, out=m[k])
    ref = json.loads((D1 / "bounds_summary.json").read_text(encoding="utf-8"))["D1_kappa"]
    for label, idx in groups.items():
        if round(float(kappa.fit(m[1], idx)[0]), 4) != ref[label]["kappa_rms"]:
            raise ValueError(f"k=1 regression failed: {label}")

    rng = np.random.default_rng(BOOT_SEED)
    b = {k: np.empty((boot_count, *shape)) for k in KS}
    mid_boot = np.empty_like(b[1])
    used = boot_count
    for draw in range(boot_count):
        # The random order of these iid draws is already a uniform grouping
        # conditional on the wall counts. Cells, rotations and k share the draw.
        order = rng.integers(N_WALLS, size=N_WALLS)
        weights = np.bincount(order, minlength=N_WALLS) / N_WALLS
        b[1][draw] = recorded @ weights
        mid_boot[draw] = midrank @ weights
        for k, values in grouped_matrices(margins, order):
            b[k][draw] = values
        if perf_counter() - start >= 1200 and draw + 1 >= 1000 and boot_count > 1000:
            used = 1000
            break

    results = {str(k): scale_results(m[k], b[k][:used], names, groups) for k in KS}
    tie_mask = np.any(np.diff(np.sort(data["scores"], axis=-1), axis=-1) == 0, axis=-1)
    offdiag = ~np.eye(len(names), dtype=bool)
    audit = dict(tied_score_games_offdiagonal=int(tie_mask[offdiag].sum()),
                 games_offdiagonal=int(tie_mask[offdiag].size),
                 focal_tied_games_offdiagonal=int((margins == 0).any(axis=-1)[:, offdiag].sum()),
                 midrank=scale_results(midrank.mean(axis=-1), mid_boot[:used], names, groups))
    return dict(source=str(source), names=names, subsets=groups, ks=KS, n_walls=N_WALLS,
                partitions=PARTITIONS, partition_seed=PARTITION_SEED, bootstrap_seed=BOOT_SEED,
                boot=used, requested_boot=boot_count, partitions_per_bootstrap=1, probit_clip=CLIP,
                k1_policy="recorded D1 ranks; score midrank sensitivity in k1_tie_audit",
                k1_tie_audit=audit, results=results)


def write_outputs(result, folder):
    results = result["results"]
    table = ["|k|子集|尺度|interaction_share|95% 区间|Hodge|κ_rms|p_rms|评分极差|it240 对 S42|it240 最坏行|",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, scales in results.items():
        for scale, values in scales.items():
            for group, m in values["subsets"].items():
                lo, hi = m["interaction_share_ci95"]
                table.append(f"|{k}|{group}|{scale}|{m['interaction_share']:.5f}|[{lo:.5f}, {hi:.5f}]|"
                             f"{m['hodge_cycle_share']:.5f}|{m['kappa_rms']:.5f}|{m['p_rms']:.4f}|"
                             f"{m['rating_spread']:.5f}|{values['it240_vs_S42']:.5f}|{m['it240']['worst_row']:.5f}|")
    (folder / "table.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    with plotting(folder) as plt:
        for key, title, filename in [("interaction_share", "Interaction share", "e2_luck.png"),
                                     ("hodge_cycle_share", "Hodge cycle share", "e2_hodge.png")]:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
            for ax, group in zip(axes, ("nonrandom9", "strong7")):
                for scale, color, mark in [("linear", "#23667d", "o"), ("probit", "#c57630", "s")]:
                    stats = [v[scale]["subsets"][group] for v in results.values()]
                    lo, hi = np.array([v[key + "_ci95"] for v in stats]).T
                    ax.fill_between(KS, lo, hi, color=color, alpha=.15)
                    ax.plot(KS, [v[key] for v in stats], marker=mark, label=scale, color=color, ms=4)
                ax.set_xscale("log")
                ax.set_xticks(KS, [str(k) for k in KS], rotation=45)
                ax.minorticks_off()
                ax.set(title=group, xlabel="Games per group (k)", ylabel=title, ylim=(0, None))
                ax.legend()
            fig.savefig(folder / filename, dpi=160)
            plt.close(fig)
    audit = result["k1_tie_audit"]
    values = [results[k]["linear"]["subsets"]["nonrandom9"]["interaction_share"] for k in ("1", "50")]
    (folder / "README.md").write_text(
        "# E2 运气刻度盘\n\n"
        f"每格每轮换将 200 牌山随机分组，组内加总各座点数再排名，并列取平均。点估计用 20 个划分（种子 {PARTITION_SEED}）。\n"
        f"bootstrap B={result['boot']}（种子 {BOOT_SEED}），每次有放回抽 200 个牌山，用抽取顺序随机分组一次。所有格子、轮换和 k 共用同次下标。\n"
        "先平均组、轮换和划分，再对矩阵做拟合；probit 对每个观测和重采样矩阵分别取 Φ⁻¹(clip((m+1.5)/3, 0.0001, 0.9999))。\n"
        "两尺度均用变换后 B−M 构造零分布，图带为 bootstrap 百分位 95% 区间。\n"
        f"k=1 主表沿用原始顺位以对齐 D1。非对角 {audit['games_offdiagonal']} 场有 {audit['tied_score_games_offdiagonal']} 场同分，"
        f"其中 {audit['focal_tied_games_offdiagonal']} 场涉及焦点。纯点数平均名次的完整 k=1 指标另见 JSON 的 k1_tie_audit.midrank。\n"
        f"nonrandom9 线性交互占比从 k=1 的 {values[0]:.5f} 到 k=50 的 {values[1]:.5f}。\n"
        "每个子集的最坏行均排除 it240 自身。合并点数时沿用原有对局记录，策略的打法保持不变。\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1", type=Path, default=D1)
    parser.add_argument("--boot", type=int, choices=(1000, 2000), default=2000)
    args = parser.parse_args()
    start = perf_counter()
    result = compute(args.d1, args.boot, start)
    folder = output_dir("E2_luck")
    write_outputs(result, folder)
    result["runtime_seconds"] = perf_counter() - start
    (folder / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                   allow_nan=False) + "\n", encoding="utf-8")
    print(folder, result["boot"], result["runtime_seconds"])
