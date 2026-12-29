"""系统测试的合并分析（docs/design/system-test-202610.md）。在本机读两台服务器交回的结果：

    python -m mjeval.campaign --probe <3090 结果目录> --panel <4080 结果目录> --config configs/eval/campaign_probe.json \
        [--issue9 <旧评估 summary.md>] [--metrics rl_gae=<metrics.jsonl> --metrics rl_v2=<metrics.jsonl>] --out report.md

- Q1 / Q2 / Q7：面板评估的 summary.md、场况模型诊断 value_diag.md 原样并入，旧规则结果（issue #9）附在后面对照；
- Q3：推演给出的"模型 A 的首选 − 模型 B 的首选"按类别的平均优势，乘以分歧频率折算成每个半庄的名次差；
- Q4：场况模型给出的候选动作优势 vs 推演优势（相关、扣除推演噪声后的相关、斜率、符号一致率）；
- Q5：真实优势有多大、单次推演 / 单局结果的噪声有多大、分辨一个动作差要多少样本；
- Q6：决策层面的 KL 拆分（decisions.md）；
- 训练过程：两轮强化学习的 metrics.jsonl 按迭代抽样列表。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .decisions import CLASSES, load_all, set_class
from .rollout import load_results

RANK_PER_U = 1.5  # 对称效用 (3,1,-1,-3)/3 下，平均顺位 = 2.5 − 1.5·E[u]


def _top(lp: np.ndarray) -> np.ndarray:
    x = lp.astype(np.float32)
    return np.where(np.isfinite(x), x, -np.inf).argmax(1)


def rollout_section(probe: Path, cfg: dict) -> list[str]:
    r = load_results(probe)
    if r["u"] is None:
        return ["没有推演结果。"]
    d = load_all(probe)
    pos, u, have = r["pos"], r["u"], r["have"]
    compare = cfg["decisions"]["compare"]
    rows = pos["row"]
    games = json.loads((probe / "games.json").read_text(encoding="utf-8"))
    out = [f"推演：{int(have.sum())} 个局面（分歧 {int((have & pos['contested']).sum())}、对照 "
           f"{int((have & ~pos['contested']).sum())}），{r['n_jobs']} 次推演，失败 {r['n_errors']}"
           f"（{r['n_errors'] / max(1, r['n_jobs']):.2%}），总耗时 {r['sec'] / 3600:.1f} 卡·小时。"]
    if r["errors"]:
        out.append(f"失败例：{r['errors'][0]}")
    mean = np.nanmean(u, 2)  # [P, C]
    K = u.shape[2]

    def cand_index(j: int, a: int) -> int:
        hit = np.flatnonzero(pos["cand"][j] == a)
        return int(hit[0]) if len(hit) else -1

    def pair(j: int, ia: int, ib: int) -> tuple[float, float]:
        diff = u[j, ia] - u[j, ib]
        diff = diff[np.isfinite(diff)]
        if len(diff) < 2:
            return np.nan, np.nan
        return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff)))

    # ---- Q3 ----
    tops = {m: _top(d[f"lp_{m}"]) for m in compare}
    multi = d["mask"].sum(1) >= 2
    n_games = len(games)
    cmp_top = np.stack([tops[m] for m in compare], 1)
    contested_all = multi & (cmp_top != cmp_top[:, :1]).any(1)
    cls_all = np.array([set_class(rw) if c else "" for rw, c in zip(cmp_top, contested_all)], dtype=object)
    out += ["\n### Q3 模型之间的差别落在哪里（推演优势，正 = 前者的首选更好）\n",
            "每类：分歧局面上 E[u(A 的首选) − u(B 的首选)] ± 标准误（局面数）；"
            "**每半庄名次差** = −1.5 × Σ 类别（每半庄这类分歧出现的次数 × 平均优势）。\n"]
    pairs = [(a, b) for i, a in enumerate(compare) for b in compare[i + 1:]]
    for a, b in pairs:
        out += [f"\n**{a} − {b}**\n", "| 类别 | 每半庄分歧次数 | 推演局面 | 平均优势 | 标准误 | 折算名次/半庄 |", "|---|---:|---:|---:|---:|---:|"]
        total, total_var = 0.0, 0.0
        for c in CLASSES:
            dis = contested_all & (cls_all == c) & (tops[a] != tops[b])
            per_game = dis.sum() / max(1, n_games)
            vals, ses = [], []
            for j in np.flatnonzero(have & pos["contested"]):
                i = rows[j]
                if not dis[i]:
                    continue
                ia, ib = cand_index(j, int(tops[a][i])), cand_index(j, int(tops[b][i]))
                if ia < 0 or ib < 0:
                    continue
                m, se = pair(j, ia, ib)
                if np.isfinite(m):
                    vals.append(m)
                    ses.append(se)
            if not vals and per_game == 0:
                continue
            if vals:
                mu = float(np.mean(vals))
                se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan
                total += per_game * mu
                total_var += (per_game * se) ** 2 if np.isfinite(se) else 0.0
                out.append(f"| {c} | {per_game:.2f} | {len(vals)} | {mu:+.4f} | {se:.4f} | {-RANK_PER_U * per_game * mu:+.4f} |")
            else:
                out.append(f"| {c} | {per_game:.2f} | 0 | — | — | — |")
        out.append(f"| **合计** | | | | | **{-RANK_PER_U * total:+.4f} ± {RANK_PER_U * np.sqrt(total_var):.4f}** |")

    # ---- Q4 ----
    critics = [k[3:] for k in d if k.startswith("uq_")]
    out += ["\n### Q4 场况模型在动作层面靠不靠谱\n",
            "x = 场况模型给的 u(Q(候选)) − u(Q(第一个候选))，y = 推演的同一差值（K 次公共随机数平均）。"
            "扣噪声相关 = 相关 / √(y 的可靠度)，可靠度 = 1 − 平均(推演标准误²) / Var(y)。符号一致率只算 |y| > 2 倍标准误的。\n",
            "| 场况模型 | 局面 | 相关 | 扣噪声相关 | 斜率 y~x | 符号一致率 | 其中分歧点相关 | 对照点相关 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cr in critics:
        xs, ys, ses, kinds = [], [], [], []
        for j in np.flatnonzero(have):
            i = rows[j]
            dc = d["cand"][i]
            for ci in range(1, pos["cand"].shape[1]):
                a0, a1 = int(pos["cand"][j][0]), int(pos["cand"][j][ci])
                if a1 < 0:
                    continue
                k0, k1 = np.flatnonzero(dc == a0), np.flatnonzero(dc == a1)
                if not len(k0) or not len(k1):
                    continue
                q = d[f"uq_{cr}"][i]
                m, se = pair(j, ci, 0)
                if not np.isfinite(m) or not np.isfinite(q[k1[0]]) or not np.isfinite(q[k0[0]]):
                    continue
                xs.append(float(q[k1[0]] - q[k0[0]]))
                ys.append(m)
                ses.append(se)
                kinds.append(bool(pos["contested"][j]))
        if len(xs) < 10:
            out.append(f"| {cr} | {len(xs)} | — | — | — | — | — | — |")
            continue
        x, y, se, kd = map(np.asarray, (xs, ys, ses, kinds))
        corr = float(np.corrcoef(x, y)[0, 1])
        rel = 1 - float(np.mean(se ** 2)) / max(float(np.var(y)), 1e-12)
        dis = corr / np.sqrt(rel) if rel > 0 else np.nan
        slope = float(np.polyfit(x, y, 1)[0])
        sig = np.abs(y) > 2 * se
        agree = float((np.sign(x[sig]) == np.sign(y[sig])).mean()) if sig.any() else np.nan
        c_con = float(np.corrcoef(x[kd], y[kd])[0, 1]) if kd.sum() > 10 else np.nan
        c_ctl = float(np.corrcoef(x[~kd], y[~kd])[0, 1]) if (~kd).sum() > 10 else np.nan
        out.append(f"| {cr} | {len(x)} | {corr:.3f} | {dis:.3f} | {slope:.3f} | {agree:.1%}（{int(sig.sum())}） | {c_con:.3f} | {c_ctl:.3f} |")

    # ---- Q5 ----
    out += ["\n### Q5 信号有多大、噪声有多大\n"]
    for name, sel in (("分歧点", have & pos["contested"]), ("对照点", have & ~pos["contested"])):
        gaps, sd_pair, sd_single = [], [], []
        for j in np.flatnonzero(sel):
            mm = mean[j]
            ok = np.isfinite(mm)
            if ok.sum() < 2:
                continue
            best = int(np.nanargmax(mm))
            for ci in np.flatnonzero(ok):
                if ci == best:
                    continue
                gaps.append(float(mm[best] - mm[ci]))
                dd = u[j, best] - u[j, ci]
                sd_pair.append(float(np.nanstd(dd, ddof=1)))
                sd_single.append(float(np.nanstd(u[j, ci], ddof=1)))
        if not gaps:
            continue
        g, sp, ss = np.array(gaps), np.array(sd_pair), np.array(sd_single)
        out.append(f"- **{name}**：最好候选领先其余候选的平均差 {g.mean():.4f}（中位数 {np.median(g):.4f}，"
                   f"注意含 K={K} 次推演的选择偏差）；单次推演的标准差 {ss.mean():.3f}，同种子配对差的标准差 {sp.mean():.3f}。"
                   f"用单局结果（不配对）分辨中位数大小的差、2 倍标准误需要约 {int(4 * 2 * ss.mean() ** 2 / max(np.median(g), 1e-6) ** 2)} 个样本，"
                   f"配对推演约 {int(4 * sp.mean() ** 2 / max(np.median(g), 1e-6) ** 2)} 个。")
    out.append(f"- 有争议局面占合法动作 ≥ 2 的决策点 {float(contested_all[multi].mean()):.2%}，"
               f"每半庄（一个座位）约 {contested_all.sum() / max(1, n_games):.1f} 个。")
    return out


def metrics_section(name: str, path: Path) -> list[str]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    it_rows = [r for r in rows if "kl_ref" in r]
    evals = [r for r in rows if "eval" in r]
    out = [f"\n### 训练过程：{name}（{len(it_rows)} 次迭代）\n",
           "| 迭代 | KL(π‖π₀) | 熵 | approx_kl | 截断 | 优势 std | 摸牌运气 rms | V_g 局末差 | 副露率 | 放铳率 |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if it_rows:
        picks = sorted({0, 4, 9, 24, 49} | set(range(99, len(it_rows), 100)) | {len(it_rows) - 1})
        for i in picks:
            if i >= len(it_rows):
                continue
            r = it_rows[i]
            al = r.get("align", {}).get("vg", {})
            pl = r.get("play", {})
            out.append(f"| {r['iteration']} | {r['kl_ref']:.4f} | {r['entropy']:.3f} | {r['approx_kl_old']:.5f} | "
                       f"{r['clip_frac']:.3f} | {r.get('adv_raw_std', float('nan')):.4f} | {r.get('chance_luck_rms', float('nan')):.3f} | "
                       f"{al.get('end_gap', float('nan')):+.3f} | {pl.get('call', float('nan')):.3f} | {pl.get('deal_in', float('nan')):.3f} |")
    if evals:
        out.append("\n训练内评估：" + "，".join(f"{r['iteration']}: {json.dumps(r['eval'], ensure_ascii=False)[:80]}" for r in evals[-6:]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=Path, default=None)
    ap.add_argument("--panel", type=Path, default=None)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--issue9", type=Path, default=None)
    ap.add_argument("--metrics", action="append", default=[], help="名字=metrics.jsonl 路径")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    lines = ["# 系统测试报告\n", "问题与判据见 docs/design/system-test-202610.md。\n"]
    if args.panel:
        for name, title in (("summary.md", "Q1 / Q2 / Q7 面板评估"), ("value_diag.md", "Q4 场况模型（状态层面）")):
            p = args.panel / name
            if p.exists():
                lines += [f"\n## {title}\n", p.read_text(encoding="utf-8")]
    if args.issue9 and args.issue9.exists():
        lines += ["\n## Q7 对照：旧规则评估（issue #9）\n", args.issue9.read_text(encoding="utf-8")]
    if args.probe:
        p = args.probe / "decisions.md"
        if p.exists():
            lines += ["\n## Q3 / Q6 决策层面\n", p.read_text(encoding="utf-8")]
        lines += ["\n## Q3 / Q4 / Q5 推演\n"] + rollout_section(args.probe, cfg)
        cal = args.probe / "calibrate.md"
        if cal.exists():
            lines += ["\n## Q4 对照：人类验证集上的 critic 校准\n", cal.read_text(encoding="utf-8")]
    if args.metrics:
        lines.append("\n## 训练过程")
        for m in args.metrics:
            name, path = m.split("=", 1)
            lines += metrics_section(name, Path(path))
    text = "\n".join(lines) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
