"""D 主图的立体版，a 换成名次空间里的盒子，b、c 沿用 draw.py。python draw_box.py [en]
空间：拿第一到第四的比例（和为 100%），正好三维。外框是每种名次都在 25 ± R 个百分点以内的全部可能，一个正八面体。
竖直向上是标准计分的方向，左右是两头（第一、第四）与中间（第二、第三）的多少。只奖第一与只罚第四的方向在它两侧对称。三个方向等比例，没有拉伸。
彩色曲面是七条线的平滑轨迹连成的面，线之间是插值，只表示训练走过的地方，不是能到达的边界。"""
import re, sys, numpy as np; from pathlib import Path
HERE = Path(__file__).resolve().parent; src = (HERE / "draw.py").read_text(encoding="utf-8"); A = src.index("# ================================================================ a"); B = src.index("# ================================================================ b"); exec(compile(src[:A], "draw", "exec"))
R, AZ, EL = 7.0, *(int(x) for x in next((v[4:].split(",") for v in sys.argv if v.startswith("view")), (24, 16)))                                                           # 外框半宽（百分点），视角
z = np.load(HERE.parents[2] / "explanation/v14_elo/lines/fit.npz"); P, PB = 100 * z["C"] - 25, 100 * z["cb"] - 25
Q = np.array([np.array([3, 1, -1, -3]) / 20 ** .5, np.array([1, -1, -1, 1]) / 2, np.array([1, -3, 3, -1]) / 20 ** .5])   # 上、右、纵深
ca, sa, ce, se = *(f_(np.radians(AZ)) for f_ in (np.cos, np.sin)), *(f_(np.radians(EL)) for f_ in (np.cos, np.sin))
def pr(d): u, v, w = np.moveaxis(np.asarray(d) @ Q.T, -1, 0); x, y = ca * v + sa * w, -sa * v + ca * w; return np.stack([x, ce * u + se * y, ce * y - se * u], -1)   # 屏幕横、纵、远近（大为远）
V = np.array([[a if i in (0, k) else -a for i in range(4)] for a in (R, -R) for k in (1, 2, 3)]); ED = [(i, j) for i in range(6) for j in range(i + 1, 6) if not np.allclose(V[i], -V[j])]; FA = [[i for i in range(6) if np.isclose(V[i, k], s * R)] for k in range(4) for s in (1, -1)]
front = lambda face: pr(V[face].mean(0))[2] < 0
a = at(6, 8, 238, 218); a.set_aspect("equal"); a.axis("off"); xy = pr(V)
for i, j in ED:
    vis = any(front(g) for g in FA if i in g and j in g); a.plot(xy[[i, j], 0], xy[[i, j], 1], color="#8b9bb4" if vis else "#c3cddd", lw=1.0 if vis else .7, ls="-" if vis else (0, (4, 3)), zorder=1 if vis else 0, solid_capstyle="round")
T = np.arange(0, 201, 4); basis = lambda s: np.stack([np.log1p(np.asarray(s) / 10) ** j for j in (1, 2)], 1); p0 = P[ix["pi0"]]; TR = []; PT = {}
for l in COL:
    k = np.arange(10, 201, 10) if l in ("L-3", "L0", "L+3") else np.arange(50, 201, 50); I = [ix[f"{l}_{s:03d}"] for s in k]; w = 1 / PB[:, I].std(0).mean(1)[:, None]; TR.append(p0 + basis(T) @ np.linalg.lstsq(basis(k) * w, (P[I] - p0) * w, rcond=None)[0]); PT[l] = I
TR = np.array(TR); th = np.linspace(0, 6, 97); i0 = np.minimum(th.astype(int), 5); fr = (th - i0)[:, None, None]; sh = TR[i0] * (1 - fr) + TR[i0 + 1] * fr; RGB = np.array([mpl.colors.to_rgb(c) for c in COL.values()]); rgb = RGB[i0] * (1 - fr[:, :, 0]) + RGB[i0 + 1] * fr[:, :, 0]
from matplotlib.collections import PolyCollection
S2 = pr(sh); quad, col, dep = [], [], []
for i in range(96):
    for j in range(len(T) - 1):
        q = S2[[i, i, i + 1, i + 1], [j, j + 1, j + 1, j]]; quad.append(q[:, :2]); dep.append(q[:, 2].mean()); m = .28 + .42 * j / len(T); col.append(1 - m * (1 - rgb[i]))
o = np.argsort(dep)[::-1]; a.add_collection(PolyCollection([quad[i] for i in o], facecolors=[col[i] for i in o], edgecolors=[col[i] for i in o], lw=.25, zorder=2))
for s in (50, 100, 150): j = int(np.argmin(abs(T - s))); a.plot(S2[:, j, 0], S2[:, j, 1], color="w", lw=.7, alpha=.9, zorder=3)
for n, (l, c) in enumerate(COL.items()):
    s = pr(TR[n]); e = pr(P[PT[l]]); a.scatter(e[:, 0], e[:, 1], s=4.5, color=1 - .75 * (1 - RGB[n]), edgecolor="w", lw=.25, zorder=4); a.plot(s[:, 0], s[:, 1], color=c, lw=1.6, zorder=5, solid_capstyle="round"); a.scatter(*s[-1, :2], s=26, color=c, edgecolor="w", lw=.7, zorder=6)
    dx, dy, h = {"L-3": (6, -1, "left"), "L-2": (6, 2, "left"), "L-1": (4, 7, "left"), "L0": (3, 8, "center"), "L+1": (-3, 8, "right"), "L+2": (-5, 6, "right"), "L+3": (-6, 1, "right")}[l]; a.annotate(nm(l), s[-1, :2], (dx, dy), textcoords="offset points", ha=h, va="center", fontsize=6.8, zorder=9)
s = pr(p0); a.scatter(*s[:2], s=24, color=TEXT, edgecolor="w", lw=.7, zorder=7); a.annotate("$\\pi_0$", s[:2], (0, -9), textcoords="offset points", ha="center", fontsize=8.5)
for u, c, lab in (((3, -1, -1, -1), COL["L-3"], t("争第一", "First")), ((3, 1, -1, -3), COL["L0"], t("标准", "Standard")), ((1, 1, 1, -3), COL["L+3"], t("避第四", "Not fourth"))):
    u = np.array(u, float); u /= np.linalg.norm(u); d0, d1 = pr(p0 + 3.9 * u)[:2], pr(p0 + 6.9 * u)[:2]; a.annotate("", d1, d0, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=9); a.annotate(lab, d1, (0, 7), textcoords="offset points", ha="center", va="center", fontsize=6.8)
m = 1.03 * abs(xy[:, :2]).max(0); a.set(xlim=(-m[0], m[0]), ylim=(-m[1], m[1]))
print("终点（上、右、纵深）", {l: (TR[n][-1] @ Q.T).round(1).tolist() for n, l in enumerate(COL)}, "起点", (p0 @ Q.T).round(1), "最大偏离", abs(P).max().round(1))
exec(compile(src[B:].replace("K = 100 *", "import matplotlib.patheffects as pe; [x.set_path_effects([pe.withStroke(linewidth=2.2, foreground='w')]) for x in a.texts if x.get_text()]; K = 100 *").replace('"partD" if EN else "partD_zh"', '"partD_box" if EN else "partD_box_zh"'), "draw", "exec"))
