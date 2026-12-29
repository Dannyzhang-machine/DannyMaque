"""截面图：避开第四 × Elo，斜线是拿第一的比例。右侧是各线按自己计分的进步。"""
import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
import schedule as S
sys.stdout.reconfigure(encoding="utf-8")
H = Path(__file__).resolve().parent; z = np.load(H / "fit.npz"); e, eb, C, cb = z["e"], z["eb"], z["C"], z["cb"]; N = S.NAMES; ix = {a: i for i, a in enumerate(N)}
plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 9, "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a96", "xtick.color": "#666", "ytick.color": "#666", "axes.linewidth": .7})
p0 = ix["pi0"]; a4 = 100 - 100 * C[:, 3]; f1 = 100 * C[:, 0]; T = np.array([0] + list(range(10, 201, 10))); d = eb - eb[:, [p0]]
A = np.c_[np.ones(87), a4, f1]; k = np.linalg.lstsq(A, e, rcond=None)[0]; r = e - A @ k
print("Elo = %.1f + %.2f 避四 + %.2f 一位; 只用避四 R2 %.3f, 两者 R2 %.3f, 残差 %.2f" % (*k, np.corrcoef(a4, e)[0, 1]**2, 1 - r.var() / e.var(), r.std()))
idx = lambda l: [p0] + [ix[f"{l}_{t:03d}"] for t in T[1:]]
def smooth(y, s, deg=3):
    g = lambda t: np.log1p(np.asarray(t) / 10); X = np.stack([g(T) ** j for j in range(1, deg + 1)], 1)[1:]
    b = np.linalg.lstsq(X / s[1:, None], (y[1:] - y[0]) / s[1:], rcond=None)[0]; t = np.linspace(0, 200, 201)
    return y[0] + np.stack([g(t) ** j for j in range(1, deg + 1)], 1) @ b
col = {"L-3": "#c0662a", "L0": "#5f5e58", "L+3": "#2f6ca3"}; nm = {"L-3": "L−3 只奖第一", "L0": "L0 标准顺位", "L+3": "L+3 只罚第四"}
fig = plt.figure(figsize=(9.8, 4.7)); gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1], wspace=.2, left=.065, right=.985, top=.9, bottom=.115); ax = fig.add_subplot(gs[0])
xl, yl = (70.1, 78.9), (1482.5, 1513.5); xx = np.array(xl)
for v in range(14, 34, 2):
    y = k[0] + k[1] * xx + k[2] * v; ax.plot(xx, y, color="#e4e1d8", lw=.8, zorder=0)
    yy = k[0] + k[1] * 78.75 + k[2] * v; xt = (1512.6 - k[0] - k[2] * v) / k[1]
    if yl[0] + 1 < yy < yl[1] - 1.5: ax.text(78.8, yy, f"{v}%", fontsize=7, color="#a09c8e", ha="right", va="bottom")
    elif xl[0] + .3 < xt < 78.4: ax.text(xt, 1512.7, f"{v}%", fontsize=7, color="#a09c8e", ha="center", va="bottom")
ends = {}
for l in S.LINES:
    I = idx(l); se = np.maximum(d[:, I].std(0), .1); sx = 100 * cb[:, I, 3].std(0); X, Y = smooth(a4[I], sx), smooth(e[I], se); ends[l] = (X, Y)
    ax.scatter(a4[I][1:], e[I][1:], s=11, color=col[l], alpha=.32, lw=0, zorder=2); ax.plot(X, Y, color=col[l], lw=1.9, zorder=3, solid_capstyle="round")
    for t in (10, 50, 100, 200): ax.scatter(X[t], Y[t], s=24 if t < 200 else 50, color=col[l], edgecolor="w", lw=.9, zorder=4)
    fr = (X - X[0]) / (X[-1] - X[0]); print(l, "避四走完比例 10/20/30/50/100轮", fr[[10, 20, 30, 50, 100]].round(2), "Elo", Y[[10, 20, 30, 50, 100, 200]].round(1))
for t, o in ((10, (3, 9)), (50, (7, 8)), (100, (6, 10))): ax.annotate(f"{t} 轮" if t == 10 else str(t), (ends["L+3"][0][t], ends["L+3"][1][t]), o, textcoords="offset points", fontsize=7.5, color="#777")
for l, o, ha in (("L-3", (-8, 13), "left"), ("L0", (-9, 7), "right"), ("L+3", (-8, -13), "right")): ax.annotate(nm[l], (ends[l][0][-1], ends[l][1][-1]), o, textcoords="offset points", fontsize=9, color="#333", ha=ha)
i = ix["it240"]; ax.scatter(a4[i], e[i], s=30, marker="D", color="#333", zorder=4); ax.annotate("it240", (a4[i], e[i]), (7, -3), textcoords="offset points", fontsize=8, color="#555")
ax.scatter(a4[p0], e[p0], s=75, marker="*", color="#333", zorder=5); ax.annotate("起点 $\\pi_0$", (a4[p0], e[p0]), (-3, -14), textcoords="offset points", ha="center", fontsize=8.5, color="#333")
nw = [ix[f"L0_{t:03d}"] for t in T[1:] if t % 50]; ax.errorbar(71.1, 1505.5, xerr=100 * cb[:, nw, 3].std(0).mean(), yerr=d[:, nw].std(0).mean(), color="#999", lw=.9); ax.text(71.5, 1505.5, "单个新快照的\n一倍标准误", va="center", fontsize=7.5, color="#888")
ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xlabel("避开第四的比例（%）"); ax.set_ylabel("Elo（起点 = 1500）"); ax.set_title("同一起点，三种目标走出三条路", loc="left", fontsize=10.5); ax.text(.995, .02, "斜线：拿第一的比例大致相同", transform=ax.transAxes, ha="right", fontsize=7.5, color="#a09c8e")
b = fig.add_subplot(gs[1])
for l in S.LINES:
    u = np.array(json.load(open(H.parents[2] / f"server_archives/20261222_v9/3090/configs/v9/{l}.json"))["utility"]); I = idx(l); y = 100 * (C[I] - C[p0]) @ u; s = np.maximum(100 * ((cb[:, I] - cb[:, [p0]]) @ u).std(0), .05); Y = smooth(y, s)
    b.scatter(T[1:], y[1:], s=11, color=col[l], alpha=.32, lw=0); b.plot(range(201), Y, color=col[l], lw=1.9); b.text(203, Y[-1], l.replace("-", "−"), va="center", fontsize=9, color="#333"); print(l, "自己计分提高 10/50/100/200", Y[[10, 50, 100, 200]].round(2))
b.axhline(0, color="#ddd", lw=.7, zorder=0); b.set_xlim(0, 225); b.set_xticks([0, 50, 100, 150, 200]); b.set_xlabel("训练轮数"); b.set_ylabel("比起点多得的分 ×100"); b.set_title("按各自的计分，都在进步", loc="left", fontsize=10.5)
fig.savefig(H / "section.png", dpi=170)
