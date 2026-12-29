"""读 results/full/analysis.json，写 results/full/summary.md 和图。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "full"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 9.5, "axes.titlecolor": INK,
})
CAP_FLAG = 0.02


def f(d, k=3):
    s = f"{d['v']:.{k}f}"
    if "lo" in d:
        s += f" [{d['lo']:.{k}f}, {d['hi']:.{k}f}]"
    return s


def pig_keys(res):
    ks = [k for k in res if k.startswith("pig_")]
    return sorted(ks, key=lambda k: (res[k]["meta"]["D"], res[k]["meta"]["c"]))


def label(r):
    m = r["meta"]
    if m["game"] == "pig":
        return f"Pig D={m['D']} c={m['c']:g}"
    return {"c4": "四子棋 5x4", "race": "独立高斯竞速"}[m["game"]]


def table(res):
    rows = ["| 规则 | 触顶 | 平均掷骰 | 实力跨度 | R² | 全局宽度 | 对称部分 | 循环部分 | 连接后循环 | 连接后宽度 "
            "| 多方交互（M 预测） | 多方交互（A 预测） |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ["race"] + pig_keys(res) + (["c4"] if "c4" in res else []):
        r = res[k]
        g, ln, m = r["global_"], r["link"], r.get("multiway")
        meta = r["meta"]
        cap = f"{meta['capped_frac']:.2%}" if "capped_frac" in meta else "—"
        if meta.get("capped_frac", 0) > CAP_FLAG:
            cap = f"**{cap}**"
        roll = f"{meta['mean_rolls']:.0f}" if "mean_rolls" in meta else "—"
        rows.append(f"| {label(r)} | {cap} | {roll} | {r['spread']:.3f} | {g['r2']['v']:.3f} | {f(g['width'])} | "
                    f"{f(g['sym'])} | {f(g['cyc'])} | {f(ln['cyc'])} | {f(ln['width'])} | "
                    f"{f(m['width']) if m else '—'} | {f(m['A']['width']) if m else '—'} |")
    return "\n".join(rows)


def local_spread(r, x):
    v = [r["ratings"][m] for m in x["members"]]
    return max(v) - min(v)


def shape_params(r):
    p = r["profile"]
    w = [x["width"]["v"] for x in p]
    rel = [x["width"]["v"] / max(1e-9, local_spread(r, x)) for x in p]
    lr2 = [x["r2"]["v"] for x in p]
    n = len(w)
    third = max(1, n // 3)
    lo, mid, hi = (sum(w[:third]) / third, sum(w[third:n - third]) / max(1, n - 2 * third),
                   sum(w[-third:]) / third)
    peak = max(range(n), key=lambda i: w[i])
    avg3 = lambda a: (sum(a[:third]) / third, sum(a[third:n - third]) / max(1, n - 2 * third), sum(a[-third:]) / third)
    return dict(bottom=lo, middle=mid, top=hi, peak_pos=(peak + 0.5) / n, top_window=w[-1],
                rel=avg3(rel), lr2=avg3(lr2))


def shape_table(res):
    rows = ["| 规则 | 局部宽度 下 / 中 / 上 1/3 | 最强窗口 | 峰值位置（0=最弱） | 宽度/局部跨度 下 / 中 / 上 "
            "| 局部 R² 下 / 中 / 上 | 多方交互 下 / 中 / 上 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k in ["race"] + pig_keys(res) + (["c4"] if "c4" in res else []):
        r = res[k]
        s = shape_params(r)
        mw = "—"
        if "multiway_profile" in r:
            v = [x["width_M"]["v"] for x in r["multiway_profile"]]
            n = len(v)
            t = n // 3
            mw = f"{sum(v[:t]) / t:.3f} / {sum(v[t:n - t]) / (n - 2 * t):.3f} / {sum(v[-t:]) / t:.3f}"
        rows.append(f"| {label(r)} | {s['bottom']:.3f} / {s['middle']:.3f} / {s['top']:.3f} | "
                    f"{s['top_window']:.3f} | {s['peak_pos']:.2f} | "
                    f"{' / '.join(f'{x:.2f}' for x in s['rel'])} | {' / '.join(f'{x:.2f}' for x in s['lr2'])} | {mw} |")
    return "\n".join(rows)


def band(ax, prof, key, color, name, sub=None):
    xs = [p["start_rank"] + 2.5 for p in prof]
    get = (lambda p: p[key]) if sub is None else (lambda p: p[key][sub])
    v = [get(p)["v"] for p in prof]
    if "lo" in get(prof[0]):
        ax.fill_between(xs, [get(p)["lo"] for p in prof], [get(p)["hi"] for p in prof],
                        color=color, alpha=0.18, linewidth=0)
    ax.plot(xs, v, color=color, linewidth=2, label=name)


def fig_profiles(res):
    keys = pig_keys(res)
    Ds = sorted({res[k]["meta"]["D"] for k in keys})
    cs = sorted({res[k]["meta"]["c"] for k in keys})
    fig, axes = plt.subplots(len(cs), len(Ds), figsize=(2.6 * len(Ds), 2.1 * len(cs) + 0.6),
                             sharex=True, sharey=True, squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for k in keys:
        r = res[k]
        ax = axes[cs.index(r["meta"]["c"]), Ds.index(r["meta"]["D"])]
        ax.set_visible(True)
        band(ax, r["profile"], "width", BLUE, "局部宽度（1v3）")
        band(ax, r["multiway_profile"], "width_M", ORANGE, "多方交互（混合阵容）")
        t = f"D={r['meta']['D']}  c={r['meta']['c']:g}"
        if r["meta"]["capped_frac"] > CAP_FLAG:
            t += f"  触顶 {r['meta']['capped_frac']:.0%}"
        ax.set_title(t)
        ax.tick_params(labelleft=True, labelbottom=True)
    for ax in axes[-1]:
        ax.set_xlabel("实力排名（窗口中心，弱 → 强）")
    for row in axes:
        row[0].set_ylabel("去噪 RMS")
    h, l = next(a for a in axes.ravel() if a.get_visible()).get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Pig 宽度剖面（6 策略滑动窗口，阴影 = rep bootstrap 95% 区间）", y=1.04, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "pig_profiles.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_global(res):
    keys = pig_keys(res)
    cs = sorted({res[k]["meta"]["c"] for k in keys})
    panels = [("全局宽度", lambda r: r["global_"]["width"]),
              ("对称部分（1v3 不抵消）", lambda r: r["global_"]["sym"]),
              ("连接后循环", lambda r: r["link"]["cyc"]),
              ("多方交互（M 预测）", lambda r: r["multiway"]["width"])]
    colors = [BLUE, ORANGE, AQUA]
    fig, axes = plt.subplots(1, len(panels), figsize=(11, 2.8), sharey=False)
    d0 = [k for k in keys if res[k]["meta"]["D"] == 0]
    for ax, (title, get) in zip(axes, panels):
        for c, col in zip(cs, colors):
            ks = d0 + [k for k in keys if res[k]["meta"]["c"] == c and res[k]["meta"]["D"] > 0]
            xs = [res[k]["meta"]["D"] for k in ks]
            v = [get(res[k]) for k in ks]
            ax.errorbar(xs, [x["v"] for x in v], yerr=[[x["v"] - x["lo"] for x in v], [x["hi"] - x["v"] for x in v]],
                        color=col, linewidth=2, marker="o", markersize=4, capsize=2, label=f"c={c:g}")
        ax.set_title(title)
        ax.set_xlabel("扣分 D")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("去噪 RMS")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "pig_global.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_controls(res):
    ks = [k for k in ("race", "c4") if k in res]
    fig, axes = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 2.6), squeeze=False)
    for ax, k in zip(axes[0], ks):
        band(ax, res[k]["profile"], "width", BLUE, "局部宽度")
        ax.set_title(label(res[k]))
        ax.set_xlabel("实力排名（窗口中心，弱 → 强）")
    axes[0][0].set_ylabel("去噪 RMS")
    fig.tight_layout()
    fig.savefig(OUT / "controls_profiles.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def g_table(g):
    hdr = ("| 规则 | 同质三家：全体 / 下 / 中 / 上 1/3 | 混合三家：全体 | 混合：下 1/3 | 混合：中 1/3 | 混合：上 1/3 "
           "| 混合上 1/3：不同最优应对数 / 固定最优 |")
    rows = [hdr, "|---|---:|---:|---:|---:|---:|---|"]
    keys = sorted([k for k in g if k.startswith("pig_")], key=lambda k: (g[k]["meta"]["D"], g[k]["meta"]["c"]))
    keys += [k for k in g if k == "c4"]
    for k in keys:
        r = g[k]
        h = " / ".join(f"{r['homogeneous'][st]['G_cv']['v']:+.3f}" for st in ("all", "bottom", "middle", "top"))
        mf = r.get("mixed_fields")
        cell = lambda st: (f"{mf[st]['G_cv']['v']:+.3f} [{mf[st]['G_cv']['lo']:+.3f}, {mf[st]['G_cv']['hi']:+.3f}]"
                           if mf else "—")
        extra = f"{mf['top']['n_distinct_br']} / {mf['top']['fixed_best']}" if mf else "—"
        name = "四子棋 5x4（单个对手）" if k == "c4" else f"Pig D={r['meta']['D']} c={r['meta']['c']:g}"
        rows.append(f"| {name} | {h} | {cell('all')} | {cell('bottom')} | {cell('middle')} | {cell('top')} | {extra} |")
    return "\n".join(rows)


def fig_g(g):
    keys = [k for k in g if k.startswith("pig_") and "mixed_fields" in g[k]]
    if not keys:
        return
    cs = sorted({g[k]["meta"]["c"] for k in keys})
    panels = [("混合三家（全体）", "all"), ("混合三家（下 1/3）", "bottom"), ("混合三家（上 1/3）", "top")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    d0 = [k for k in keys if g[k]["meta"]["D"] == 0]
    for ax, (title, st) in zip(axes, panels):
        for c, col in zip(cs, [BLUE, ORANGE, AQUA]):
            ks = d0 + sorted([k for k in keys if g[k]["meta"]["c"] == c and g[k]["meta"]["D"] > 0],
                             key=lambda k: g[k]["meta"]["D"])
            xs = [g[k]["meta"]["D"] for k in ks]
            v = [g[k]["mixed_fields"][st]["G_cv"] for k in ks]
            ax.errorbar(xs, [x["v"] for x in v], yerr=[[x["v"] - x["lo"] for x in v], [x["hi"] - x["v"] for x in v]],
                        color=col, linewidth=2, marker="o", markersize=4, capsize=2, label=f"c={c:g}")
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("扣分 D")
    axes[0].set_ylabel("G：知道阵容能多得的顺位优势")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "pig_G.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def ratings_table(res, key, top=8):
    r = res[key]["ratings"]
    s = sorted(r.items(), key=lambda x: -x[1])
    return ", ".join(f"{n} {v:+.3f}" for n, v in s[:top])


def main():
    res = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    fig_profiles(res)
    fig_global(res)
    fig_controls(res)
    gpath = OUT / "g.json"
    g = json.loads(gpath.read_text(encoding="utf-8")) if gpath.exists() else None
    if g:
        fig_g(g)
    md = ["# v10 全量结果（自动生成）", "",
          "数值为去噪 RMS（每格），方括号为对 rep bootstrap 的 95% 区间。", "", table(res), "",
          "## 宽度剖面的形状参数", "", shape_table(res), ""]
    if g:
        md += ["## 最优策略是否依赖阵容（G，交叉验证，区间为对 rep 分块刀切 95%）", "", g_table(g), ""]
    md += ["## 各规则最强的策略", ""]
    for k in pig_keys(res) + (["c4"] if "c4" in res else []):
        md.append(f"- {label(res[k])}: {ratings_table(res, k)}")
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
