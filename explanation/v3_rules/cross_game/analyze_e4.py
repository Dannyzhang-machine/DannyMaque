"""Aggregate complete E4 cells, check their protocol, fit both payoff scales."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from games import ALL, GAMES
from plot_map import draw
from protocol import KS, dispersion, observed, probit
from run_all import FULL, PAPER, ROOT, VERSION, cell_path, metadata

FIELDS = ("interaction_share", "r2_single", "kappa_rms", "kappa_rms/sigma_single",
          "p_rms", "noise_corrected_rms", "hodge_cycle_share", "rating_spread/sigma_single")


def read_game(root, game):
    seats, names, _ = ALL[game]
    pools = len(names)
    rank = raw = None
    meta = None
    moments = np.empty((2, pools, pools))
    dial = {}
    elapsed = draws = 0.
    for i in range(pools):
        for j in range(pools):
            path = cell_path(root, game, i, j)
            with np.load(path, allow_pickle=False) as d:
                current = json.loads(str(d["meta"]))
                if meta is None:
                    meta = current
                    shape = (pools, pools, meta["reps"] or 1)
                    rank, raw = np.empty(shape), np.empty(shape)
                expected = metadata(game, i, j, meta["reps"], meta["seed"], meta["width"])
                if expected != current:
                    raise ValueError(f"Inconsistent cell settings in {path}")
                if meta["reps"]:
                    scores = d["scores"]
                    if scores.shape != (meta["reps"], seats, seats):
                        raise ValueError(f"Wrong raw score dimensions in {path}")
                    r, v, m, ks = observed({"scores": scores})
                    if game == "connect4":
                        draws += (scores[:, :, 0] == 0).mean() / pools**2
                else:
                    r, v, m, ks = d["rank"], d["raw"], d["seconds"], dict(zip(KS, d["dial"]))
                rank[i,j], raw[i,j], moments[:, i,j] = r, v, m
                for k, pair in ks.items():
                    if k not in dial:
                        dial[k] = np.empty((2, pools, pools))
                    dial[k][:,i,j] = pair
                elapsed += float(d["cpu_seconds"])
    return meta, rank, raw, moments, dial, elapsed, draws


def mahjong_rows(e2_path=None):
    bounds = ROOT / "paper/data_summaries/20261204_bounds/summary.json"
    pools = json.loads(bounds.read_text(encoding="utf-8"))["D1_kappa"]
    rows = {}
    for subset in ("nonrandom9", "strong7"):
        data = pools[subset]
        rows[subset] = {key: data.get(key) for key in FIELDS}
        rows[subset]["p_rms"] = data["p_rms_vs_zero_interaction"]
    default_e2 = PAPER.parent / "E2_luck/summary.json"
    e2_path = e2_path if e2_path is not None else (default_e2 if default_e2.exists() else None)
    rank_source = None
    if e2_path is not None:
        e2 = json.loads(e2_path.read_text(encoding="utf-8"))
        linear = e2["results"]["1"]["linear"]
        # E2 reports means and ratings. Its underlying D1 ranks supply the
        # pooled single-game SD, which cannot be recovered from cell means.
        candidates = [ROOT / "explanation/v3_rules/data/D1_all.npz", Path(e2["source"])]
        focal = None
        for path in candidates:
            path = path / "D1_all.npz" if path.is_dir() else path
            if path.is_file():
                with np.load(path, allow_pickle=False) as blocks:
                    if blocks["names"].tolist() != e2["names"]:
                        raise ValueError("D1 strategy order differs from E2")
                    focal = 1.5 - blocks["ranks"].diagonal(axis1=-2, axis2=-1)
                np.testing.assert_allclose(focal.mean(axis=(-2, -1)), linear["matrix"], atol=1e-12)
                rank_source = str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
                break
        for pool, row in rows.items():
            stats = linear["subsets"][pool]
            for key in ("interaction_share", "r2_single", "hodge_cycle_share"):
                row[key] = stats[key]
            if focal is not None:
                idx = e2["subsets"][pool]
                sigma, noise = dispersion(np.asarray(linear["matrix"])[np.ix_(idx,idx)],
                                          (focal[np.ix_(idx,idx)]**2).mean(axis=(-2,-1)))
                row["sigma_single"], row["noise_share"] = sigma, noise
                row["kappa_rms/sigma_single"] = stats["kappa_rms"]/sigma
                row["rating_spread/sigma_single"] = stats["rating_spread"]/sigma
    return dict(source_bounds=str(bounds.relative_to(ROOT)),
                source_e2=str(e2_path.relative_to(ROOT) if e2_path.is_relative_to(ROOT) else e2_path) if e2_path else None,
                source_single_game_sd=rank_source, pools=rows)


def metrics(v, second, common, bootstrap):
    matrix = v.mean(-1)
    sigma, noise = dispersion(matrix, second)
    row = {key: None for key in FIELDS}
    if common:
        from shared_stats import calculate
        row.update(calculate(common, matrix, bootstrap, sigma))
    row.update(sigma_single=sigma, noise_share=noise, matrix=matrix.tolist())
    return row


def summarize(root, game, common, boot):
    meta, rank, raw, moments, dial, elapsed, draws = read_game(root, game)
    seats, _, full = ALL[game]
    reps = meta["reps"]
    raw_sigma, _ = dispersion(raw.mean(-1), moments[1])
    if not raw_sigma > 0:
        raise ValueError(f"Cannot standardize {game}: raw single-game SD is zero")
    exact = not reps
    raw /= raw_sigma
    rank_boot = raw_boot = None
    if common and not exact:
        from shared_stats import paired_boot
        rank_boot, raw_boot = paired_boot(common, rank, raw, boot)
    row = dict(method="exact" if exact else "MC", n_rep=reps or None, seats=seats,
               seed=meta["seed"] if reps else None, policies=meta["policies"],
               single_core_cell_cpu_seconds=elapsed, raw_score_sigma=raw_sigma,
               estimated_full_cell_cpu_seconds=elapsed * (full/reps if reps else 1) if elapsed else None,
               rank=metrics(rank, moments[0], common, rank_boot),
               raw_standardized=metrics(raw, moments[1]/raw_sigma**2, common, raw_boot))
    if game == "connect4":
        row.update(board=[meta["width"], meta["width"]-1], draw_rate=draws)
    row["dial"] = {}
    for k in KS:
        if k not in dial:
            row["dial"][str(k)] = dict(groups=0, linear=None, probit=None, noise_share=None)
            continue
        matrix, second = dial[k]
        _, noise = dispersion(matrix, second)
        linear = linked = None
        if common:
            from shared_stats import interaction
            linear = interaction(common, matrix)
            linked = interaction(common, probit(matrix, seats))
        row["dial"][str(k)] = dict(groups=None if exact else reps//k, linear=linear,
                                   probit=linked, noise_share=noise, rank_matrix=matrix.tolist())
    return row


def format_num(val):
    return "" if val is None else f"{val:.5g}"


def table(report):
    lines = ["# E4 " + ("冒烟" if report["smoke"] else "结果"), "",
             "每个格子轮换所有焦点座位。两种收益都用非对角格子拟合。空格表示缺少输入。", "",
             "| 游戏 | 收益 | rep | "+" | ".join(FIELDS)+" |",
             "|---|---|---|"+"---:|"*len(FIELDS)]
    for name, game in report["games"].items():
        for key in ("rank", "raw_standardized"):
            vals = [format_num(game[key][f]) for f in FIELDS]
            lines.append("| "+" | ".join([name, key, str(game["n_rep"] or "exact"), *vals])+" |")
    refs = report["mahjong"]["pools"]
    vals = [" / ".join(format_num(refs[s][f]) or "—" for s in refs) for f in FIELDS]
    lines.append("| 麻将 D1 nonrandom9 / strong7 | rank | 200 | "+" | ".join(vals)+" |")
    curves = ["", "## 合并 k 局后重新排名", "",
              "| 游戏 | k | 完整组数 | 线性交互占比 | probit 交互占比 | 顺位噪声占比 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, game in report["games"].items():
        for k, d in game["dial"].items():
            curves.append("| "+" | ".join([name, k, str(d["groups"] if d["groups"] is not None else "exact"),
                          *[format_num(d[f]) for f in ("linear", "probit", "noise_share")]])+" |")
    return "\n".join([lines[0], *curves, "", "## 单局收益与麻将 D1 对照", *lines[1:]])+"\n"


def report_games(root, output, games, boot, e2=None):
    from shared_stats import load_common
    common = load_common()
    rows = {game: summarize(root, game, common, boot) for game in games}
    smoke = any(row["n_rep"] and row["n_rep"] != ALL[game][2] for game, row in rows.items())
    report = dict(protocol_version=VERSION, smoke=smoke, bootstrap=boot, games=rows,
                  estimator="common.kappa" if common else "unavailable", mahjong=mahjong_rows(e2))
    output.mkdir(parents=True, exist_ok=True)
    (output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (output/"table.md").write_text(table(report), encoding="utf-8")
    if common:
        plotted = dict(rows)
        for subset, ref in report["mahjong"]["pools"].items():
            if ref.get("noise_share") is not None:
                plotted["D1 "+subset] = {"dial": {"1": {"linear": ref["interaction_share"],
                                                        "noise_share": ref["noise_share"]}}}
        draw(output/"e4_map.png", plotted, smoke)
    else:
        print("common/kappa.py unavailable: official interaction statistics and map pending.")
    for name, row in rows.items():
        print(name, "n =", row["n_rep"] or "exact", "interaction =", row["rank"]["interaction_share"],
              "cell CPU s =", round(row["single_core_cell_cpu_seconds"], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FULL, help="input E4 cell root")
    parser.add_argument("--report", type=Path, default=PAPER)
    parser.add_argument("--game", choices=["all", *ALL], default="all")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--e2", type=Path)
    a = parser.parse_args()
    report_games(a.out, a.report, list(GAMES) if a.game == "all" else [a.game], a.bootstrap, a.e2)
