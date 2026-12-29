"""汇总 runs/ 下各训练的验证集评估，生成对比表并选出最佳训练。

    python -m mjgrp.report --runs runs --out runs/summary.md --best-file runs/BEST

选择规则：按 valid_select 的 perm_nll（训练目标，越小越好）取最小者。
主线与对照差距小于 --tie 时优先选主线 grp_transformer：更简单的结论，也方便后续统一。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MAIN_RUN = "grp_transformer"


def load_runs(root: Path) -> dict[str, dict]:
    runs = {}
    for report in sorted(root.glob("*/eval_valid_select.json")):
        name = report.parent.name
        if name.startswith("_"):
            continue
        data = json.loads(report.read_text(encoding="utf-8"))
        meta_path = report.parent / "run_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        metrics_path = report.parent / "metrics.jsonl"
        epochs = metrics_path.read_text(encoding="utf-8").strip().splitlines() if metrics_path.exists() else []
        runs[name] = {"metrics": data["metrics"], "temperature": data.get("temperature"), "meta": meta,
                      "epochs": len(epochs), "boundary": data.get("boundary_cases_majsoul", [])}
    return runs


def pick_best(runs: dict[str, dict], tie: float) -> str:
    best = min(runs, key=lambda name: runs[name]["metrics"]["perm_nll"])
    if MAIN_RUN in runs and runs[MAIN_RUN]["metrics"]["perm_nll"] - runs[best]["metrics"]["perm_nll"] < tie:
        return MAIN_RUN
    return best


def render(runs: dict[str, dict], best: str, tie: float) -> str:
    lines = ["# GRP 训练结果汇总（valid_select）", "",
             f"均匀猜测 perm_nll = {next(iter(runs.values()))['metrics']['baseline_uniform_perm_nll']:.4f}；"
             f"恒猜 0 的 utility_mse = {next(iter(runs.values()))['metrics']['baseline_zero_utility_mse']:.4f}。",
             f"选择规则：perm_nll 最小；与主线 {MAIN_RUN} 差距 < {tie} 时选主线。**选中：{best}**", "",
             "| 训练 | 参数量 | epoch | 卡数 | 全局批量 | 温度 | perm_nll | rank_nll | rank_ECE | utility_mse | 东场 | 南1–3 | 南4 | 西入+ | 天凤 | 雀魂 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v: "—" if v is None else f"{v:.4f}"  # noqa: E731
    for name, run in sorted(runs.items(), key=lambda kv: kv[1]["metrics"]["perm_nll"]):
        m, meta = run["metrics"], run["meta"]
        r, p = m["by_round"], m["by_platform"]
        mark = " ★" if name == best else ""
        lines.append(f"| {name}{mark} | {meta.get('parameters', '—'):,} | {run['epochs']} | {meta.get('world_size', '—')} | "
                     f"{meta.get('global_batch_games', '—')} | {fmt(run['temperature'])} | {m['perm_nll']:.4f} | "
                     f"{m['rank_nll']:.4f} | {m['rank_ece']:.4f} | {m['utility_mse']:.4f} | {fmt(r['east'])} | "
                     f"{fmt(r['south1-3'])} | {fmt(r['south4_all_last'])} | {fmt(r['west_plus'])} | "
                     f"{fmt(p['tenhou'])} | {fmt(p['majsoul'])} |")
    lines += ["", "分层列为每个边界等权的 perm_nll。南4 应明显低于东场：越接近终局，名次越确定。", "",
              f"## 边界局面（{best}，雀魂）", "", "| 局面 | 点数 | 四家一位概率 | 四家期望效用 |", "|---|---|---|---|"]
    for row in runs[best]["boundary"]:
        first = " / ".join(f"{seat[0]:.2f}" for seat in row["rank_probs"])
        util = " / ".join(f"{u:+.2f}" for u in row["expected_utility"])
        lines.append(f"| {row['case']} | {', '.join(str(s) for s in row['scores'])} | {first} | {util} |")
    if best in runs and runs[best]["meta"].get("autotune"):
        lines += ["", f"## 自动配置（{best}）", ""] + [f"- {note}" for note in runs[best]["meta"]["autotune"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/summary.md"))
    parser.add_argument("--best-file", type=Path, default=None)
    parser.add_argument("--tie", type=float, default=0.002)
    args = parser.parse_args(argv)
    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit(f"{args.runs} 下没有 eval_valid_select.json")
    best = pick_best(runs, args.tie)
    text = render(runs, best, args.tie)
    args.out.write_text(text, encoding="utf-8")
    if args.best_file:
        args.best_file.write_text(best + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
