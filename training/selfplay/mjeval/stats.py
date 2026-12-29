"""汇总：按块的区间、配对差、面板、序贯检验。

- 观测单位是"块"（一个评估单元里某个挑战者的全部局：block 个种子 × 4 个座位）。块内的局共享牌山、彼此相关，
  所以区间按块间方差算：95% 区间 = 1.96 × 块均值的标准差 / √块数。
- 每个挑战者两组数：原始效用 u（真实名次的效用）与运气修正后 u_corr。两者都是无偏的，u_corr 的方差更小。
- 配对差：同一格式、同一块上 挑战者 − 参照。两者打的是同样的种子与对手安排，块均值逐块相减。
- 对称效用 (3,1,−1,−3)/3 下，平均顺位 = 2.5 − 1.5 × 平均效用，所以效用差 Δu 对应顺位差 −1.5 Δu。
- 面板：各格式的配对差按 share 加权平均；同时列出最差的格式。
- 序贯检验（SPRT）：在指定格式（默认主格式）上，对每块的修正后配对差 d_i 累计
      LLR = (δ/σ²) Σ (d_i − δ/2)，σ² 为 d_i 的样本方差
  LLR ≥ ln((1−β)/α) 判"挑战者至少好 δ"，≤ ln(β/(1−α)) 判"没有好 δ"，之间继续。边看边停时用它，而不是看区间是否跨 0。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .config import SYMMETRIC, EvalConfig
from .worker import scan_parts


def _ci(x) -> tuple[float, float]:
    a = np.asarray(x, dtype=float)
    if len(a) < 2:
        return (float(a.mean()) if len(a) else float("nan")), float("nan")
    return float(a.mean()), float(1.96 * a.std(ddof=1) / math.sqrt(len(a)))


def block_means(records: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in records]))


def sprt(d: np.ndarray, delta: float, alpha: float, beta: float, min_blocks: int) -> dict:
    n = len(d)
    upper, lower = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
    if n < max(2, min_blocks):
        return {"blocks": n, "llr": 0.0, "upper": upper, "lower": lower, "decision": "继续（块数不足）"}
    var = float(np.var(d, ddof=1))
    llr = float(delta / var * np.sum(d - delta / 2)) if var > 0 else 0.0
    decision = "接受：至少好 δ" if llr >= upper else "拒绝：没有好 δ" if llr <= lower else "继续"
    return {"blocks": n, "llr": llr, "upper": upper, "lower": lower, "decision": decision, "sigma_block": math.sqrt(var)}


def summarize(cfg: EvalConfig, out_dir: Path) -> dict:
    parts = scan_parts(out_dir)
    sym = tuple(cfg.utility) == SYMMETRIC
    fmts = {f.name: f for f in cfg.formats}
    res: dict = {"formats": {}, "paired": {}, "panel": {}, "sprt": {}, "symmetric": sym,
                 "reference": cfg.reference}
    for (fmt, ch), blocks in sorted(parts.items()):
        if fmt not in fmts or ch not in cfg.challengers:
            continue
        recs = [r for b in blocks.values() for r in b]
        u_blocks = [block_means(b, "u") for b in blocks.values()]
        has_corr = all("u_corr" in r for r in recs)
        e = {"blocks": len(blocks), "games": len(recs), "u": _ci(u_blocks),
             "avg_rank": 1.0 + float(np.mean([r["rank"] for r in recs])),
             "rank_rate": np.bincount([r["rank"] for r in recs], minlength=4).astype(float).tolist()}
        e["rank_rate"] = [x / len(recs) for x in e["rank_rate"]]
        e["avg_rank_ci"] = 1.5 * e["u"][1] if sym else float("nan")
        if has_corr:
            c_blocks = [block_means(b, "u_corr") for b in blocks.values()]
            e["u_corr"] = _ci(c_blocks)
            e["var_ratio_game"] = float(np.var([r["u"] for r in recs]) / max(np.var([r["u_corr"] for r in recs]), 1e-12))
            e["var_ratio_block"] = (float(np.var(u_blocks, ddof=1) / max(np.var(c_blocks, ddof=1), 1e-12))
                                    if len(blocks) > 2 else float("nan"))
            for k in ("luck_deal", "luck_own_draw", "luck_other_draw"):
                e[f"sd_{k}"] = float(np.std([r.get(k, 0.0) for r in recs]))
            e["samples_per_game"] = float(np.mean([r.get("n_samples", 0) for r in recs]))
            e["encode_sec_per_game"] = float(np.mean([r.get("encode_sec", 0.0) for r in recs]))
            e["score_sec_per_game"] = float(np.mean([r.get("score_sec", 0.0) for r in recs]))
        res["formats"].setdefault(fmt, {})[ch] = e

    ref = cfg.reference
    if ref:
        for fmt in fmts:
            if (fmt, ref) not in parts:
                continue
            rb = parts[(fmt, ref)]
            for ch in cfg.challengers:
                if ch == ref or (fmt, ch) not in parts:
                    continue
                cb = parts[(fmt, ch)]
                common = sorted(set(rb) & set(cb))
                if len(common) < 2:
                    continue
                p = {"blocks": len(common)}
                for key in ("u", "u_corr"):
                    if not all(key in r for i in common for r in cb[i] + rb[i]):
                        continue
                    a = np.array([block_means(cb[i], key) for i in common])
                    b = np.array([block_means(rb[i], key) for i in common])
                    p[key] = _ci(a - b)
                    p[f"{key}_corr_ab"] = float(np.corrcoef(a, b)[0, 1]) if len(common) > 2 else float("nan")
                res["paired"].setdefault(fmt, {})[ch] = p
        # 面板：按 share 加权的配对差、最差格式
        for ch in cfg.challengers:
            if ch == ref:
                continue
            for key in ("u_corr", "u"):
                rows = [(fmts[f].share, res["paired"][f][ch][key]) for f in res["paired"]
                        if ch in res["paired"][f] and key in res["paired"][f][ch]]
                if not rows:
                    continue
                w = np.array([s for s, _ in rows])
                means = np.array([m for _, (m, _) in rows])
                halves = np.array([h for _, (_, h) in rows])
                worst = min(res["paired"], key=lambda f: res["paired"][f].get(ch, {}).get(key, (math.inf,))[0])
                res["panel"][ch] = {"key": key, "diff": float((w * means).sum() / w.sum()),
                                    "ci95": float(math.sqrt(((w * halves) ** 2).sum()) / w.sum()),
                                    "worst_format": worst, "worst": res["paired"][worst][ch][key]}
                break
        sp = cfg.sprt
        if sp.get("enabled"):
            fmt = sp.get("format") or cfg.primary.name
            delta = float(sp["delta_utility"]) if "delta_utility" in sp else float(sp["delta"]) / 1.5
            for ch in cfg.challengers:
                if ch == ref or (fmt, ch) not in parts or (fmt, ref) not in parts:
                    continue
                cb, rb = parts[(fmt, ch)], parts[(fmt, ref)]
                key = "u_corr" if all("u_corr" in r for b in cb.values() for r in b) else "u"
                common = sorted(set(rb) & set(cb))
                d = np.array([block_means(cb[i], key) - block_means(rb[i], key) for i in common])
                res["sprt"][ch] = sprt(d, delta, float(sp["alpha"]), float(sp["beta"]), int(sp["min_blocks"])) | {
                    "format": fmt, "key": key, "delta_utility": delta}
    return res


def _fmt_ci(m, h, scale=1.0, digits=4):
    return f"{m * scale:+.{digits}f} ± {abs(h * scale):.{digits}f}"


def write_summary(cfg: EvalConfig, out_dir: Path, extra: dict | None = None) -> str:
    s = summarize(cfg, out_dir)
    if extra:
        s["run"] = extra
    sym = s["symmetric"]
    lines = ["# 评估汇总\n"]
    if extra:
        lines.append(f"已运行 {extra.get('elapsed_h', 0):.2f} 小时 / 预算 {cfg.hours:.2f} 小时；"
                     f"已完成单元 {extra.get('units_done', 0)}，进行中 {extra.get('units_inflight', 0)}。\n")
    lines.append("效用越高越好（对称效用下 平均顺位 = 2.5 − 1.5 × 效用）。区间为 95%，按块间方差。"
                 "u = 真实名次的效用；u_corr = 减去运气项后的效用（同样无偏，方差更小）。\n")
    for fmt, chs in s["formats"].items():
        f = cfg.format(fmt)
        opp = f.opponent if f.kind == "1v3" else "、".join(f.pool)
        lines += [f"\n## {fmt}（{'1v3 对 ' if f.kind == '1v3' else '混合桌，对手池 '}{opp}）\n",
                  "| 挑战者 | 块 / 局 | 平均顺位 | u | u_corr | 方差缩小（局 / 块） | 一~四位 |",
                  "|---|---|---:|---:|---:|---|---|"]
        for ch, e in chs.items():
            uc = _fmt_ci(*e["u_corr"]) if "u_corr" in e else "—"
            vr = f"{e['var_ratio_game']:.2f}× / {e['var_ratio_block']:.2f}×" if "var_ratio_game" in e else "—"
            rk = f"{e['avg_rank']:.4f}" + (f" ± {e['avg_rank_ci']:.4f}" if sym else "")
            lines.append(f"| {ch} | {e['blocks']} / {e['games']} | {rk} | {_fmt_ci(*e['u'])} | {uc} | {vr} | "
                         f"{' / '.join(f'{x:.3f}' for x in e['rank_rate'])} |")
    if s["paired"]:
        lines += [f"\n## 配对差（挑战者 − 参照 {s['reference']}，正数表示挑战者更好）\n",
                  "| 格式 | 挑战者 | 块 | Δu | Δu_corr | 块均值相关（u / u_corr） |" + (" 折合顺位差（修正后） |" if sym else ""),
                  "|---|---|---:|---:|---:|---|" + ("---:|" if sym else "")]
        for fmt, chs in s["paired"].items():
            for ch, p in chs.items():
                du = _fmt_ci(*p["u"]) if "u" in p else "—"
                dc = _fmt_ci(*p["u_corr"]) if "u_corr" in p else "—"
                corr = f"{p.get('u_corr_ab', float('nan')):.2f} / {p.get('u_corr_corr_ab', float('nan')):.2f}"
                row = f"| {fmt} | {ch} | {p['blocks']} | {du} | {dc} | {corr} |"
                if sym:
                    key = "u_corr" if "u_corr" in p else "u"
                    row += f" {_fmt_ci(*p[key], scale=-1.5)} |"
                lines.append(row)
    if s["panel"]:
        lines += ["\n## 面板（各格式配对差按 share 加权）\n", "| 挑战者 | 依据 | 加权 Δu | 最差格式 | 最差格式 Δu |",
                  "|---|---|---:|---|---:|"]
        for ch, p in s["panel"].items():
            lines.append(f"| {ch} | {p['key']} | {_fmt_ci(p['diff'], p['ci95'])} | {p['worst_format']} | "
                         f"{_fmt_ci(*p['worst'])} |")
    if s["sprt"]:
        lines += ["\n## 序贯检验\n", "| 挑战者 | 格式 | 块 | LLR | 边界 | 结论 |", "|---|---|---:|---:|---|---|"]
        for ch, r in s["sprt"].items():
            lines.append(f"| {ch} | {r['format']} | {r['blocks']} | {r['llr']:+.2f} | [{r['lower']:.2f}, {r['upper']:.2f}] | "
                         f"{r['decision']} |")
    luckrows = [(fmt, ch, e) for fmt, chs in s["formats"].items() for ch, e in chs.items() if "samples_per_game" in e]
    if luckrows:
        lines += ["\n## 运气修正的成本与分解（每局）\n",
                  "| 格式 | 挑战者 | 局面数 | 编码秒 | 打分秒 | 运气项标准差：配牌 / 自己摸牌 / 他家摸牌 |", "|---|---|---:|---:|---:|---|"]
        for fmt, ch, e in luckrows:
            lines.append(f"| {fmt} | {ch} | {e['samples_per_game']:.0f} | {e['encode_sec_per_game']:.2f} | "
                         f"{e['score_sec_per_game']:.2f} | {e['sd_luck_deal']:.3f} / {e['sd_luck_own_draw']:.3f} / "
                         f"{e['sd_luck_other_draw']:.3f} |")
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return text
