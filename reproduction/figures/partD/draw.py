"""D 主图。python draw.py 出中文图，python draw.py en 出英文图。数据来自 prepare.py 的 data.npz。"""
import sys; from pathlib import Path; import numpy as np, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
# ---------------------------------------------------------------- 颜色，激进到保守由暖到冷
TEXT, GREY, FAINT = "#1b2440", "#7d88a3", "#b4bccd"
COL = {"L-3": "#ff5a2c", "L-2": "#ff9427", "L-1": "#ffc526", "L0": "#2fc98b", "L+1": "#12b9cb", "L+2": "#4c9bff", "L+3": "#6a63f0"}
TOP = "#f0287f"; HEAT = ["#ffffff", "#d3f8e6", "#7fe8cf", "#2fcfc0"]
# ----------------------------------------------------------------
HERE = Path(__file__).resolve().parent; EN = "en" in sys.argv[1:]; t = lambda zh, en: en if EN else zh
mpl.rcParams.update({"font.family": "Arial" if EN else "Microsoft YaHei", "mathtext.fontset": "stix", "font.size": 7.2, "text.color": TEXT, "axes.edgecolor": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 2, "ytick.major.pad": 2, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True})
W, H = 448, 236; f = plt.figure(figsize=(W / 72, H / 72), dpi=400); at = lambda x, y, a, b: f.add_axes([x / W, y / H, a / W, b / H]); tx = lambda x, y, s, **k: f.text(x / W, y / H, s, **{"va": "center", **k})
Z = np.load(HERE / "data.npz"); ix = {a: i for i, a in enumerate(Z["names"])}; E, D, SE = Z["elo"], Z["deal"], Z["elo_se"]; nm = lambda l: l.replace("-", "−")
# ================================================================ a
a = at(35, 28, 200, 194); p = ix["pi0"]
def path(l):
    T = np.arange(10, 201, 10) if l in ("L-3", "L0", "L+3") else np.arange(50, 201, 50); I = [ix[f"{l}_{k:03d}"] for k in T]; g = lambda s: np.log1p(np.asarray(s) / 10); n = 2; s = np.linspace(0, 200, 201)
    def sm(y, w): V = np.stack([g(T) ** j for j in range(1, n + 1)], 1); b = np.linalg.lstsq(V / w[:, None], (y[I] - y[p]) / w, rcond=None)[0]; return y[p] + np.stack([g(s) ** j for j in range(1, n + 1)], 1) @ b
    w = np.maximum(SE[I], .3); return I, sm(D, w), sm(E, w)
for l, c in COL.items():
    I, x, y = path(l); big = len(I) > 4
    a.plot(x, y, color=c, lw=8 if big else 5, alpha=.16, solid_capstyle="round", zorder=1); a.scatter(D[I], E[I], s=7, color=mpl.colors.to_hex(np.array(mpl.colors.to_rgb(c)) * .55 + .45), lw=0, zorder=2)
    a.plot(x, y, color=c, lw=1.7 if big else 1.1, solid_capstyle="round", zorder=3); a.scatter(x[-1], y[-1], s=34, color=c, edgecolor="w", lw=.8, zorder=5)
    dx, dy, h = {"L-3": (2, -20, "center"), "L-2": (6, 0, "left"), "L-1": (6, 3, "left"), "L0": (-15, 1, "right"), "L+1": (-6, 2, "right"), "L+2": (-6, 3, "right"), "L+3": (12, -7, "left")}[l]; a.annotate(nm(l), (x[-1], y[-1]), (dx, dy), textcoords="offset points", ha=h, va="center", fontsize=7.2)
a.scatter(D[p], E[p], s=30, color=TEXT, edgecolor="w", lw=.8, zorder=6); a.annotate("$\\pi_0$", (D[p], E[p]), (-1, -11), textcoords="offset points", fontsize=8.5)
s = ix["it240"]; a.scatter(D[s], E[s], s=62, marker="*", color=TOP, edgecolor="w", lw=.6, zorder=6); a.annotate("$\\pi_{\\mathrm{sym}}$", (D[s], E[s]), (6, 3), textcoords="offset points", fontsize=8.5)
for m in ("M-DQN", "M-Deep", "M-CQL", "M-Unseen"): a.scatter(D[ix[m]], E[ix[m]], s=13, marker="D", facecolor="w", edgecolor=GREY, lw=.8, zorder=4)
a.scatter(14.75, 1487.2, s=13, marker="D", facecolor="w", edgecolor=GREY, lw=.8); a.text(15.0, 1487.2, "Mortal", va="center", color=GREY, fontsize=6.8)
a.set(xlim=(8.6, 16.9), ylim=(1484, 1513), xticks=[9, 11, 13, 15], yticks=[1490, 1500, 1510]); a.set_xticklabels(["9", "11", "13", "15%"]); a.set_xlabel(t("放铳率", "Deal-in rate"), labelpad=3); a.set_ylabel("Elo", labelpad=2)
# ================================================================ b
S, Sb, T, Tb = Z["score"], Z["score_b"], Z["table"], Z["table_b"]; dv = lambda v: 100 * (v - v.mean(-2, keepdims=True))
for k, (v, vb, lab) in enumerate(((dv(S), dv(Sb), t(["争第一", "标准", "避第四"], ["First only", "Standard", "Fourth only"])), (dv(T), dv(Tb), t(["偏保守", "平衡", "偏激进"], ["Careful", "Mixed", "Bold"])))):
    b = at(278 + 90 * k, 142, 74, 80)
    for i, (l, c) in enumerate(COL.items()):
        b.fill_between(range(3), v[i] - 1.96 * vb.std(0)[i], v[i] + 1.96 * vb.std(0)[i], color=c, alpha=.22, lw=0); b.plot(range(3), v[i], color=c, lw=1.3, zorder=3); b.scatter(range(3), v[i], s=11, color=c, edgecolor="w", lw=.5, zorder=4)
    b.set(xlim=(-.2, 2.2), ylim=(-10.2, 5.6), xticks=[0, 1, 2], yticks=[-10, -5, 0, 5]); b.set_xticklabels(lab, fontsize=5.8); b.tick_params(axis="x", length=0); b.set_xlabel(t(["计分", "同桌"], ["Scoring", "Tablemates"])[k], labelpad=2)
    if k: b.set_yticklabels([]); b.spines["left"].set_visible(False); b.tick_params(axis="y", length=0)
    else: b.set_ylabel(t("得分 ×100", "Payoff ×100"), labelpad=1)
# ================================================================ c
K = 100 * Z["keep"]; c = at(304, 28, 138, 76); im = c.imshow(K, cmap=mpl.colors.LinearSegmentedColormap.from_list("h", HEAT), vmin=0, vmax=48, aspect="auto"); O = t(["L−3", "L0", "L+3", "副露", "门清"], ["L−3", "L0", "L+3", "Calls", "Closed"])
for i in range(5):
    for j in range(5): c.text(j, i, f"{K[i, j]:.0f}%", ha="center", va="center", fontsize=6.4)
c.set_xticks(range(5), O, fontsize=6.3); c.set_yticks(range(5), O, fontsize=6.3); c.tick_params(length=0); c.set_xticks(np.arange(.5, 4), minor=True); c.set_yticks(np.arange(.5, 4), minor=True); c.grid(which="minor", color="w", lw=1.4); c.tick_params(which="minor", length=0); [x.set_visible(False) for x in c.spines.values()]
c.set_xlabel(t("检验时的对手", "Opponents when tested"), labelpad=3); c.set_ylabel(t("量差距时的对手", "Opponents when measured"), labelpad=3)
for x, y, s in ((4, 229, "a"), (250, 229, "b"), (250, 111, "c")): tx(x, y, s, fontsize=9.5, weight="bold")
n = "partD" if EN else "partD_zh"; f.savefig(HERE / f"{n}.pdf"); f.savefig(HERE / f"{n}.png")
