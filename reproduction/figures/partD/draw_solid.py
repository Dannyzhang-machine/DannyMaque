"""D 主图实体版。python draw_solid.py [en]，数据来自 prepare_solid.py。
每个盒子是一种条件。左右是放铳率，前后是和牌率，向上是这种条件下的得分，五个盒子刻度相同。
实体是循环赛 39 个策略任意混用能得到的全部结果（凸包）。圆点始终是 π_sym，三角是这种条件下 39 个策略里得分最高的。"""
import sys; from pathlib import Path; import numpy as np, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt; from scipy.spatial import ConvexHull; from scipy.ndimage import gaussian_filter
HERE = Path(__file__).resolve().parent; exec(compile((HERE / "draw.py").read_text(encoding="utf-8").split("W, H = 448")[0], "draw", "exec"))
Z = np.load(HERE / "solid.npz"); N = list(Z["names"]); ix = {a: i for i, a in enumerate(N)}; VAL, BOOT, DEAL, WIN = Z["value"], Z["boot"], Z["deal"], Z["win"]; O = np.arange(39); SYM = ix["it240"]
RAMP = mpl.colors.LinearSegmentedColormap.from_list("r", ["#7f7bf5", "#5aa8ff", "#3fcfd0", "#6fdc9c", "#ffd65a", "#ffa54a", "#ff7a50"]); LO, HI = np.array([8.3, 18.9, -11.5]), np.array([17.2, 22.9, 5.5])
AZ, EL = np.radians(17), np.radians(13); cr = np.array([np.cos(AZ), np.sin(AZ), 0]); dn = np.array([-np.sin(AZ) * np.cos(EL), np.cos(AZ) * np.cos(EL), -np.sin(EL)]); up = np.cross(cr, dn); M = np.stack([cr, up, dn])   # 右、上、朝里
s0 = lambda x: 2 * (np.asarray(x, float) - LO) / (HI - LO) - 1
ALL = np.concatenate([s0(np.c_[DEAL, WIN, VAL[k]])[O] for k in (0, 1, 2, 3, 5)])
from scipy.optimize import minimize
QU = np.ones(3) / 3 ** .5; QF = np.array([1., 0, 0]) - QU / 3 ** .5; QF /= np.linalg.norm(QF); TW = AZ + np.radians(3); FR = np.array([np.sin(TW), -np.cos(TW), 0]); QR = np.outer([0, 0, 1], QU) + np.outer(FR, QF) + np.outer(np.cross([0, 0, 1], FR), np.cross(QU, QF))   # 与 E 同朝向：六边形在上下，方形朝读者
SG = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float) @ QR.T; SQ = np.vstack([np.eye(3), -np.eye(3)]) @ QR.T; need = lambda c: max(((ALL - c) @ SG.T).max() / 3, ((ALL - c) @ SQ.T).max() / 2) * 1.05; MID = minimize(need, ALL.mean(0), method="Nelder-Mead").x; S0 = need(MID)      # 笼子刚好装下五种条件的实体
sc = lambda x: (s0(x) - MID) / S0; L = np.array([-.45, -.55, .9]); L /= np.linalg.norm(L)
def body(a, X, n):
    h = ConvexHull(X); A, c = h.equations[:, :3], -h.equations[:, 3]; r = 2.45; g = np.linspace(-r, r, n); gx, gy = np.meshgrid(g, g); o = gx[..., None] * cr + gy[..., None] * up; nd = A @ dn; F, G = nd < -1e-9, nd > 1e-9
    t = (c[F] - o @ A[F].T) / nd[F]; tin = t.max(-1); tout = ((c[G] - o @ A[G].T) / nd[G]).min(-1); hit = tin < tout; w = np.exp((t - tin[..., None]) / .05); nn = w @ A[F]; nn /= np.linalg.norm(nn, axis=-1, keepdims=True); p = o + tin[..., None] * dn
    # 地面的影子
    f = (-3 ** .5 - o[..., 2]) / dn[2]; q = o + f[..., None] * dn; H2 = ConvexHull(X[:, :2]); sh = (q[..., :2] @ H2.equations[:, :2].T + H2.equations[:, 2] < 0).all(-1).astype(float); sh = gaussian_filter(sh, n * .012)
    a.imshow(np.dstack([np.broadcast_to([.50, .56, .68], (n, n, 3)), .24 * sh]), extent=(-r, r, -r, r), origin="lower", zorder=1, interpolation="bilinear")
    base = RAMP(np.clip((p[..., 0] * S0 + MID[0] + .82) / 1.62, 0, 1))[..., :3]; li = np.clip(nn @ L, 0, 1); hv = L - dn; hv /= np.linalg.norm(hv); sp = np.clip(nn @ hv, 0, 1) ** 28; rgb = base * (.80 + .24 * li[..., None]) + .20 * sp[..., None]; rgb = rgb * .80 + .20
    v = (p[..., 2] * S0 + MID[2] + 1) / 2 * (HI[2] - LO[2]) + LO[2]; dv = np.hypot(*np.gradient(np.where(hit, v, np.nan))); k = np.abs(v / 2 - np.round(v / 2)) * 2 / np.maximum(dv, 1e-6); line = np.nan_to_num(np.clip(1.5 - k / (n / 700), 0, 1)) * .38; rgb = rgb * (1 - line[..., None]) + np.array([.42, .27, .22]) * line[..., None]
    a.imshow(np.dstack([np.clip(rgb, 0, 1), gaussian_filter(hit.astype(float), .7)]), extent=(-r, r, -r, r), origin="lower", zorder=3, interpolation="bilinear")
P = lambda x: (np.atleast_2d(x) @ M.T)[:, :2]
from itertools import permutations
CV = np.array(sorted({p for a in (1, -1) for b in (2, -2) for p in permutations((0, a, b))}), float) @ QR.T; CE = [(i, j) for i in range(24) for j in range(i + 1, 24) if abs(((CV[i] - CV[j]) ** 2).sum() - 2) < 1e-9]; CF = [(n, 3.) for n in SG] + [(e, 2.) for e in SQ]
def box(a, big):                                                              # 截角八面体，与 E 的外框同形，这里只作坐标范围
    for i, j in CE:
        vis = any(n @ dn < 0 for n, d in CF if abs(CV[i] @ n - d) < 1e-9 and abs(CV[j] @ n - d) < 1e-9); q = P(CV[[i, j]]); inner = vis and all(n @ dn < 0 for n, d in CF if abs(CV[i] @ n - d) < 1e-9 and abs(CV[j] @ n - d) < 1e-9)
        a.plot(*q.T, color="#8b9bb4" if vis else "#c3cddd", alpha=.7 if inner else 1, lw=(.9 if vis else .6) * (1.15 if big else .9), ls="-" if vis else (0, (4, 3)), zorder=6 if vis else 0, solid_capstyle="round")
W, H = 448, 280; f = plt.figure(figsize=(W / 72, H / 72), dpi=400); at = lambda x, y, a, b: f.add_axes([x / W, y / H, a / W, b / H]); tx = lambda x, y, s, **k: f.text(x / W, y / H, s, **{"va": "center", **k})
def panel(x, y, s, k, big=False):
    a = at(x, y, s, s); a.axis("off"); a.set(xlim=(-2.38, 2.38), ylim=(-2.38, 2.38)); X = sc(np.c_[DEAL, WIN, VAL[k]]); body(a, X[O], 1100 if big else 700); box(a, big); a.set(xlim=(-2.38, 2.38), ylim=(-2.38, 2.38)); b = O[np.argmax(VAL[k][O])]; d, m = P(X[SYM])[0], P(X[b])[0]
    if b != SYM: a.plot(*np.c_[d, m], color=TEXT, lw=.9, ls=(0, (2, 1.6)), zorder=8)
    z = 1.35 if big else 1; a.plot(*m, "^", ms=6.6 * z, mfc="w", mec=TEXT, mew=1, zorder=9); a.plot(*d, "o", ms=3.4 * z, mfc=TOP, mec="w", mew=.5, zorder=10); return a, X, VAL[k][b] - VAL[k][SYM], b
a, X, *_ = panel(2, 38, 226, 1, True)
if True:                                                                         # 训练轨迹：起点到第 200 轮，盖在实体上
    T = np.arange(0, 201, 4); g = lambda s: np.stack([np.log1p(np.asarray(s) / 10) ** j for j in (1, 2)], 1); p0 = X[ix["pi0"]]; import matplotlib.patheffects as pe
    for l, c in COL.items():
        k = np.arange(10, 201, 10) if l in ("L-3", "L0", "L+3") else np.arange(50, 201, 50); y = X[[ix[f"{l}_{s:03d}"] for s in k]]; q = P(p0 + g(T) @ np.linalg.lstsq(g(k), y - p0, rcond=None)[0]); a.plot(*q.T, color=TEXT, lw=1, zorder=7, path_effects=[pe.withStroke(linewidth=2.4, foreground="w", alpha=.75)]); a.plot(*q[-1], "o", ms=4, mfc=c, mec=TEXT, mew=.7, zorder=8)
        a.annotate(nm(l) if "nm" in globals() else l.replace("-", "−"), q[-1], {"L-3": (6, -3), "L-2": (6, 4), "L-1": (7, 5), "L0": (2, -9), "L+1": (-5, 8), "L+2": (-7, 5), "L+3": (12, -9)}[l], textcoords="offset points", ha="left" if "-" in l or l == "L0" else "right", va="center", fontsize=6.6, zorder=11, path_effects=[pe.withStroke(linewidth=1.8, foreground="w")])
    a.plot(*P(p0)[0], "s", ms=4, color=TEXT, mec="w", mew=.6, zorder=9)
for (x, y, k, lab) in ((226, 157, 3, t("同桌偏保守", "Careful tablemates")), (337, 157, 5, t("同桌偏激进", "Bold tablemates")), (226, 25, 0, t("只奖第一", "First only")), (337, 25, 2, t("只罚第四", "Fourth only"))):
    _, _, gap, b = panel(x, y, 112, k); e = (BOOT[:, k, b] - BOOT[:, k, SYM]).std(); tx(x + 56, y + 112, lab, ha="center", fontsize=7.2); tx(x + 56, y + 1, t("差 ", "gap ") + (f"{gap:.1f} ± {e:.1f}" if b != SYM else "0"), ha="center", fontsize=6.8); print(lab, N[b], round(gap, 2), round(e, 2))
g = at(6, 32, 44, 44); g.axis("off"); g.set(xlim=(-.6, 1.6), ylim=(-.6, 1.6)); o0 = np.array([.05, .05])
for e, lab, off in (((1.1, 0, 0), t("放铳率", "Deal-in"), (4, -5)), ((0, 2.3, 0), t("和牌率", "Win"), (13, 3)), ((0, 0, 1.0), t("得分", "Payoff"), (0, 5))): q = o0 + P(np.array(e))[0]; g.annotate("", q, o0, arrowprops=dict(arrowstyle="-|>", color=GREY, lw=.8, mutation_scale=5, shrinkA=0, shrinkB=0), annotation_clip=False); g.annotate(lab, q, off, textcoords="offset points", ha="center", va="center", fontsize=6.2, color=GREY, annotation_clip=False)
tx(115, 269, t("标准计分，全部同桌", "Standard scoring, all tables"), ha="center")
for x, y, l in ((6, 269, "a"), (230, 269, "b"), (230, 137, "c")): tx(x, y, l, fontsize=9.5, weight="bold")
g = at(0, 0, W, 20); g.axis("off"); g.set(xlim=(0, W), ylim=(0, 20))
for x, m, c, ec, z, l in ((88, "s", TEXT, "w", 4.6, t("起点 $\\pi_0$", "Start $\\pi_0$")), (158, "o", TOP, "w", 5, "$\\pi_{\\mathrm{sym}}$"), (212, "^", "w", TEXT, 5.6, t("这种条件下得分最高的策略", "Best policy under this condition"))): g.plot(x, 9, m, ms=z, mfc=c, mec=ec, mew=.9); g.text(x + 7, 9, l, va="center")
n = "partD_solid" if EN else "partD_solid_zh"; f.savefig(HERE / f"{n}.png"); f.savefig(HERE / f"{n}.pdf")
