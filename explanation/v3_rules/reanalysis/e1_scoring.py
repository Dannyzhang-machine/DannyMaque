"""Rescore frozen D1 games in eight utility systems."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from d1_data import D1, N_WALLS, SEED, kappa, np, read_d1, subsets
from reporting import it240_metrics, output_dir, plotting


def utilities(data):
    ranks = data["ranks"]
    points = data["scores"]
    yield "sym_rank", 1.5 - ranks
    yield "saint3", data["saint3"]
    yield "raw_points", (points - 25000) / 1000
    yield "mleague", (points - 30000) / 1000 + np.array([50, 10, -10, -30])[ranks]
    yield "top_only", (ranks == 0).astype(float)
    yield "last_avoid", -(ranks == 3).astype(float)
    yield "convex_rank", np.array([4, 0, -1, -3])[ranks]
    yield "concave_rank", np.array([3, 1, 0, -4])[ranks]


def compute(source):
    names, data = read_d1(source)
    groups = subsets(names)
    weights = kappa.wall_weights(N_WALLS)
    result = dict(names=names, subsets=groups, source=str(source), boot=len(weights),
                  bootstrap_seed=SEED, n_walls=N_WALLS, rules={})
    for label, utility in utilities(data):
        focus = utility.diagonal(axis1=-2, axis2=-1) - utility.mean(axis=-1)
        sigma = float(focus[~np.eye(len(names), dtype=bool)].std())
        m, b = kappa.wall_matrices(focus.mean(axis=-1) / sigma, weights)
        rule = dict(sigma_u=sigma, matrix=m.tolist(), subsets={})
        for group, idx in groups.items():
            metrics = kappa.summarize(m, b, idx)
            metrics["kappa_rms_original"] = metrics["kappa_rms"] * sigma
            metrics["it240"] = it240_metrics(m, b, names, idx)
            rule["subsets"][group] = metrics
        result["rules"][label] = rule
    return result


def write_outputs(result, folder):
    rules = result["rules"]
    rows = ["|规则|子集|σ_u|interaction_share|κ_rms 标准化|κ_rms 原单位|p_rms|Hodge|评分极差/σ_u|it240 最坏行 [95% 区间]|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, rule in rules.items():
        for group, m in rule["subsets"].items():
            worst = m["it240"]
            lo, hi = worst["worst_row_ci95"]
            rows.append(f"|{label}|{group}|{rule['sigma_u']:.5f}|{m['interaction_share']:.5f}|"
                        f"{m['kappa_rms']:.5f}|{m['kappa_rms_original']:.5f}|{m['p_rms']:.4f}|"
                        f"{m['hodge_cycle_share']:.5f}|{m['rating_spread']:.5f}|"
                        f"{worst['worst_row']:.5f} [{lo:.5f}, {hi:.5f}]|")
    (folder / "table.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    with plotting(folder) as plt:
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        for group, offset, color in [("strong7", -.19, "#23667d"), ("nonrandom9", .19, "#d88a3d")]:
            m = [r["subsets"][group] for r in rules.values()]
            x = np.arange(len(m)) + offset
            ax.bar(x, [v["interaction_share"] for v in m], .36, label=group, color=color)
            lo, hi = np.array([v["interaction_share_ci95"] for v in m]).T
            ax.vlines(x, lo, hi, colors="black")
            for bound in (lo, hi):
                ax.hlines(bound, x - .04, x + .04, colors="black")
        ax.set_xticks(np.arange(len(rules)), list(rules), rotation=25, ha="right")
        ax.set_ylabel("Interaction share")
        ax.set_title("Scoring rules · paired wall bootstrap 95% intervals")
        ax.legend()
        fig.savefig(folder / "e1_scoring.png", dpi=160)
        plt.close(fig)
    strong = [rules[label]["subsets"]["strong7"]["interaction_share"]
              for label in ("sym_rank", "top_only", "last_avoid")]
    (folder / "README.md").write_text(
        "# E1 计分规则刻度盘\n\n"
        "200 个配对牌山，四轮换，8 种计分。名次按 0..3 索引。\n"
        "每场用焦点效用减当场四座均值，再除以全体 90 个非对角格子单场焦点值的合并标准差 σ_u（ddof=0）。\n"
        "每个格子先平均轮换，再平均牌山。三个子集共用同一 σ_u 和 10,000 组配对牌山权重，种子 2026112900。\n"
        f"strong7 交互占比为 sym_rank {strong[0]:.5f}、top_only {strong[1]:.5f}、last_avoid {strong[2]:.5f}。\n"
        "评分极差和 it240 行列均为标准化单位。最坏行区间在每次重采样后重新取行最小值。\n"
        "表中列出每个子集，JSON 另含评分向量、原单位 κ、最坏对手和对三家 it240 的最大偏离收益。图中黑线为百分位区间。\n"
        "本实验固定策略的打法，用不同计分规则重算同一批对局的收益。\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1", type=Path, default=D1)
    start = perf_counter()
    result = compute(parser.parse_args().d1)
    folder = output_dir("E1_scoring")
    write_outputs(result, folder)
    result["runtime_seconds"] = perf_counter() - start
    (folder / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                   allow_nan=False) + "\n", encoding="utf-8")
    print(folder, result["runtime_seconds"])
