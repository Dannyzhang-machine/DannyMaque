"""场况模型可信度诊断（读一次评估的 parts，不需要另外打局）。

    python -m mjeval.diag --out runs/eval/<名字> [--format mixed] [--challenger rl_v1]

评估时每个"实际发生"的局面（每次摸牌后、每局开头）都用 V_g 打过分（运气修正要用），诊断模型（默认 V_h）也打了分。
这里把这些预测与该局最终的真实效用对比。数据是 bot 自己打出来的牌局，而 V_g / V_h 是在人类牌谱上训练的——
这正是强化学习里 critic 面对的分布。

输出 <out>/value_diag.md：
1. 解释方差：R² = 1 − E[(u_end − 预测)²] / Var(u_end)，按巡目段与视角（挑战者自己摸牌 / 他家摸牌）分组；
   对比 GRP（只看本局开始时的点数）、V_g、V_h。V_g 相对 GRP 多解释的部分，就是局内信息带来的。
2. 校准：按 V_g 预测分十档，每档的平均预测与平均真实效用。系统性偏差会直接变成强化学习优势的偏差。
3. 鞅检验：同一局里挑战者自己相邻两次摸牌后 V_g 的变化均值（应 ≈ 0），按巡目段。
4. 运气修正的效果：每局效用的方差 / 修正后的方差（方差缩小倍数），以及配牌、自己摸牌、他家摸牌三类运气项的标准差。
   方差缩小倍数本身就是"V_g 作为基线有多好"的直接度量。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_rows(out: Path, fmt: str | None, challenger: str | None) -> tuple[dict, list[dict]]:
    cols: dict[str, list] = {}
    records = []
    for p in sorted((out / "parts").glob("*/*/*.json")):
        body = json.loads(p.read_text(encoding="utf-8"))
        if (fmt and body["fmt"] != fmt) or (challenger and body["challenger"] != challenger):
            continue
        dp = p.with_suffix(".diag.npz")
        recs = body["records"]
        base = len(records)
        records += recs
        if not dp.exists():
            continue
        with np.load(dp) as z:
            d = {k: z[k] for k in z.files}
        d["u_end"] = np.array([recs[i]["u"] for i in d["game"]], dtype=np.float32)
        d["game"] = d["game"].astype(np.int64) + base
        for k, v in d.items():
            cols.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in cols.items()}, records


def r2(y, pred):
    v = np.var(y)
    return float(1 - np.mean((y - pred) ** 2) / v) if v > 0 and len(y) else float("nan")


def report(out: Path, fmt: str | None, challenger: str | None) -> str:
    d, records = load_rows(out, fmt, challenger)
    lines = [f"# 场况模型诊断（{fmt or '全部格式'}，{challenger or '全部挑战者'}）\n",
             f"局数 {len(records)}；局面 {len(d.get('u_vg', []))}。效用为挑战者的最终名次效用。\n"]
    if not d:
        lines.append("没有诊断数据（运气修正关闭，或还没有结果）。")
        return "\n".join(lines)
    models = [k for k in d if k.startswith("u_") and k not in ("u_end",)]
    # 巡目段：用局内事件下标粗分（每局的第几次摸牌之后），按 kyoku 内的相对顺序
    order = np.zeros(len(d["u_vg"]), dtype=np.int64)
    key = d["game"] * 1000 + d["kyoku"]
    _, inv = np.unique(key, return_inverse=True)
    counts = np.bincount(inv)
    seen = np.zeros(len(counts), dtype=np.int64)
    for i in np.argsort(d["event_idx"] + key * 100000, kind="stable"):
        order[i] = seen[inv[i]]
        seen[inv[i]] += 1
    turn = order // 4  # 四家各摸一次约为一巡
    phase = np.select([turn < 6, turn < 12], ["0–5 巡", "6–11 巡"], "12+ 巡")
    y = d["u_end"]

    lines += ["## 1. 解释方差 R²（越高越好）\n", "| 分组 | 局面数 | " + " | ".join(models) + " |",
              "|---|---:|" + "---:|" * len(models)]
    groups = [("全部", np.ones(len(y), bool)), ("挑战者自己摸牌后", d["view_rel"] == 0),
              ("他家摸牌后", d["view_rel"] != 0)]
    groups += [(p, phase == p) for p in ("0–5 巡", "6–11 巡", "12+ 巡")]
    for name, m in groups:
        vals = []
        for k in models:
            ok = m & np.isfinite(d[k])
            vals.append(f"{r2(y[ok], d[k][ok]):.4f}" if ok.any() else "—")
        lines.append(f"| {name} | {int(m.sum())} | " + " | ".join(vals) + " |")

    lines += ["\n## 2. 校准（V_g，按预测分十档）\n", "| 档 | 局面数 | 平均预测 | 平均真实 | 差 |", "|---:|---:|---:|---:|---:|"]
    qs = np.quantile(d["u_vg"], np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(qs, d["u_vg"], side="right") - 1, 0, 9)
    for b in range(10):
        m = bins == b
        if m.any():
            lines.append(f"| {b} | {int(m.sum())} | {d['u_vg'][m].mean():+.4f} | {y[m].mean():+.4f} | "
                         f"{y[m].mean() - d['u_vg'][m].mean():+.4f} |")

    lines += ["\n## 3. 鞅检验（挑战者自己相邻两次摸牌后 V_g 的变化）\n", "| 巡目段 | 对数 | 平均变化 | 标准误 |",
              "|---|---:|---:|---:|"]
    own = np.flatnonzero(d["view_rel"] == 0)
    own = own[np.lexsort((d["event_idx"][own], d["kyoku"][own], d["game"][own]))]
    same = (d["game"][own][1:] == d["game"][own][:-1]) & (d["kyoku"][own][1:] == d["kyoku"][own][:-1])
    diff = (d["u_vg"][own][1:] - d["u_vg"][own][:-1])[same]
    ph = phase[own][:-1][same]
    for p in ("0–5 巡", "6–11 巡", "12+ 巡"):
        m = ph == p
        if m.sum() > 1:
            lines.append(f"| {p} | {int(m.sum())} | {diff[m].mean():+.5f} | {diff[m].std(ddof=1) / np.sqrt(m.sum()):.5f} |")

    if records and "u_corr" in records[0]:
        u = np.array([r["u"] for r in records])
        uc = np.array([r["u_corr"] for r in records])
        lines += ["\n## 4. 运气修正\n",
                  f"- 每局效用方差 {u.var():.4f} → 修正后 {uc.var():.4f}，**缩小 {u.var() / max(uc.var(), 1e-12):.2f} 倍**"
                  f"（同样的区间宽度，需要的局数约为原来的 1/{u.var() / max(uc.var(), 1e-12):.2f}）",
                  f"- 均值：原始 {u.mean():+.4f}，修正后 {uc.mean():+.4f}（两者都无偏，差别应在误差范围内）"]
        for k, name in (("luck_deal", "配牌"), ("luck_own_draw", "自己摸牌"), ("luck_other_draw", "他家摸牌")):
            x = np.array([r.get(k, 0.0) for r in records])
            lines.append(f"- {name}运气项：均值 {x.mean():+.4f}，标准差 {x.std():.4f}")
    text = "\n".join(lines) + "\n"
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", default=None)
    ap.add_argument("--challenger", default=None)
    args = ap.parse_args(argv)
    text = report(args.out, args.format, args.challenger)
    (args.out / "value_diag.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
