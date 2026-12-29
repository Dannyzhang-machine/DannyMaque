"""D 主图，针。python draw_needle.py [en]。坐标与 E 的外框相同：向上是自己的平均名次，水平面是三家对手谁吃亏。
数据：循环赛 39 个策略的平均名次和三家相对座位的残差（explanation/v14_elo/analysis/cage_models.npz），以及 solid.npz（prepare_solid.py）。
实体是 39 个策略的凸包，放大后横向另行拉宽。右边是三档动作差距面对五种对手。"""
import sys; from pathlib import Path; from itertools import permutations; import numpy as np, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt; from scipy.spatial import ConvexHull; import matplotlib.patheffects as pe
HERE = Path(__file__).resolve().parent; exec(compile((HERE / "draw.py").read_text(encoding="utf-8").split("W, H = 448")[0], "draw", "exec"))
sys.path.insert(0, str(HERE.parents[2] / "explanation/v14_elo/lines")); import schedule as S; ix = {a: i for i, a in enumerate(S.OLD)}
C = np.load(HERE.parents[2] / "explanation/v14_elo/analysis/cage_models.npz"); own, opp, se = C["own"], C["opp"], C["se"]
UP = 2 / 3 ** .5; A3 = np.radians([-30, 90, 210]); B3 = np.stack([np.cos(A3), np.sin(A3)]) * (2 / 3) ** .5                 # 三家各朝一个方向，等距
def xyz(v): v = np.atleast_2d(v) - 2.5; o = v[:, 1:] - v[:, 1:].mean(1, keepdims=True); return np.c_[o @ B3.T, -v[:, 0] * UP]
AZ, EL = np.radians(6), np.radians(14); cr = np.array([np.cos(AZ), np.sin(AZ), 0]); dn = np.array([-np.sin(AZ) * np.cos(EL), np.cos(AZ) * np.cos(EL), -np.sin(EL)]); up = np.cross(cr, dn); P = lambda x: np.atleast_2d(x) @ np.stack([cr, up]).T
pts = xyz(np.c_[own, 2.5 + (2.5 - own)[:, None] / 3 + opp]); h = 2.5 - own; far = lambda g: xyz(np.array([np.r_[2.5 - g, 2.5 + g * np.eye(3)[k]] for k in range(3)]))      # 得失 g 全由第 k 家承担
W, H = 448, 238; f = plt.figure(figsize=(W / 72, H / 72), dpi=400); at = lambda x, y, a, b: f.add_axes([x / W, y / H, a / W, b / H]); tx = lambda x, y, s, **k: f.text(x / W, y / H, s, **{"va": "center", **k}); HALO = [pe.withStroke(linewidth=2, foreground="w")]
# ---------------------------------------------------------------- a 笼子
a = at(0, 60, 112, 112); a.axis("off"); V = np.array(list(permutations((1, 2, 3, 4))), float); X = xyz(V); q = P(X); hull = ConvexHull(X); fs = {tuple(np.round(e, 6)) for e in hull.equations}
for i in range(24):
    for j in range(i + 1, 24):
        if abs(((V[i] - V[j]) ** 2).sum() - 2) < 1e-9: vis = any(np.dot(e[:3], dn) < 0 for e in fs if abs(X[i] @ e[:3] + e[3]) < 1e-4 and abs(X[j] @ e[:3] + e[3]) < 1e-4); a.plot(*q[[i, j]].T, color="#8b9bb4" if vis else "#c3cddd", lw=.85 if vis else .6, ls="-" if vis else (0, (4, 3)), zorder=3 if vis else 0, solid_capstyle="round")
n2 = P(pts); hv2 = n2[ConvexHull(n2).vertices]; a.fill(*hv2.T, color="#00a9a5", lw=0, zorder=5); BX = (-.026, .026, -.083, .060); a.add_patch(plt.Rectangle((BX[0], BX[2]), BX[1] - BX[0], BX[3] - BX[2], fill=False, ec=TEXT, lw=.5, zorder=6))      # 针按真实大小画，方框就是右边放大的范围
a.set(xlim=(-2.35, 2.35), ylim=(-2.35, 2.35)); a.set_aspect("equal")
# ---------------------------------------------------------------- a 放大的针，实体，横向另行拉宽，两把比例尺
def solid(ax, X, n, ext):                                                      # 凸体的柔光渲染
    hl = ConvexHull(X); A, c = hl.equations[:, :3], -hl.equations[:, 3]; gx, gy = np.meshgrid(np.linspace(ext[0], ext[1], n), np.linspace(ext[2], ext[3], int(n * (ext[3] - ext[2]) / (ext[1] - ext[0])))); o = gx[..., None] * cr + gy[..., None] * up; nd = A @ dn; F, G = nd < -1e-9, nd > 1e-9
    k = (c[F] - o @ A[F].T) / nd[F]; ti = k.max(-1); hit = ti < ((c[G] - o @ A[G].T) / nd[G]).min(-1); w = np.exp((k - ti[..., None]) / .006); nn = w @ A[F]; nn /= np.linalg.norm(nn, axis=-1, keepdims=True); L = np.array([-.55, -.6, .6]); L /= np.linalg.norm(L); hv = L - dn; hv /= np.linalg.norm(hv)
    base = np.array([.45, .87, .82])
    rgb = base * (.82 + .26 * np.clip(nn @ L, 0, 1))[..., None] + .25 * (np.clip(nn @ hv, 0, 1) ** 24)[..., None]; from scipy.ndimage import gaussian_filter as gf; ax.imshow(np.dstack([np.clip(rgb, 0, 1), gf(hit.astype(float), .8)]), extent=ext, origin="lower", zorder=3, interpolation="bilinear")
hb, wb = 204, 112; b = at(124, 16, wb, hb); b.set(xticks=[], yticks=[]); [x.set(visible=True, color=TEXT, linewidth=.6) for x in b.spines.values()]; BODYX = (BX[0], BX[1], n2[:, 1].min() - .008, n2[:, 1].max() + .004); b.set(xlim=BX[:2], ylim=BX[2:]); b.set_aspect("auto"); b.scatter(*n2.T, s=2.2, color="#4fa9a2", lw=0, zorder=4)
# 训练轨迹。高度用线内加密赛的合并读数，横向用循环赛（误差小）和新快照（误差大）按误差加权。横向误差大，七条线合起来估一个共同起点，每条线只留一个随 log 轮数的趋势
FT = np.load(HERE.parents[2] / "explanation/v14_elo/lines/fit.npz"); FN = {a: i for i, a in enumerate(FT["names"])}; mr = 2.5 + (FT["C"] @ np.arange(1, 5) - 2.5) * np.where(np.arange(87) < 39, 1, 39 / 38); PT = np.load(HERE / "path.npz"); oo, ss = np.r_[opp, PT["opp"]], np.r_[se, PT["se"]]; p0i = FN["pi0"]; g = lambda q: np.stack([np.log1p(np.asarray(q) / 10) ** k for k in (1, 2)], 1); T = np.arange(0, 201, 2); LY = {"L0": .0365, "L-1": .0245, "L+1": .0125, "L-2": .0005, "L+2": -.0165, "L-3": -.030, "L+3": -.070}
steps = lambda l: np.arange(10, 201, 10) if l in ("L-3", "L0", "L+3") else np.arange(50, 201, 50); JR = [(p0i, 0, 0)] + [(FN[f"{l}_{v:03d}"], j, np.log1p(v / 10)) for j, l in enumerate(COL) for v in steps(l)]; JX = np.zeros((len(JR), 8)); JX[:, 0] = 1
for n_, (_, j, v) in enumerate(JR): JX[n_, 1 + j] = v
JI = [x[0] for x in JR]; w = 1 / ss[JI].mean(1, keepdims=True); JB = np.linalg.lstsq(JX * w, oo[JI] * w, rcond=None)[0]; rs = (oo[JI] - JX @ JB) * w; cv = np.linalg.inv((JX * w).T @ (JX * w)); print("横向残差/误差 均方根 %.2f" % (rs ** 2).mean() ** .5, "终点横移/误差", [round(float(np.linalg.norm(JB[1 + j]) / (2 * cv[1 + j, 1 + j]) ** .5), 1) for j in range(7)])
allp = [pts]
for jl, (l, k) in enumerate(COL.items()):
    big = l in ("L-3", "L0", "L+3"); q = np.arange(10, 201, 10) if big else np.arange(50, 201, 50); I = [FN[f"{l}_{v:03d}"] for v in q]; G = g(q); fo = np.linalg.lstsq(G, mr[I] - mr[p0i], rcond=None)[0];
    def at3(v): o = mr[p0i] + g(v) @ fo; x = xyz(np.c_[o, 2.5 + (2.5 - o)[:, None] / 3 + JB[0] + np.log1p(np.asarray(v) / 10)[:, None] * JB[1 + jl]]); allp.append(x); return P(x)
    L_, D_ = at3(T), at3(q); b.plot(*L_.T, color="w", lw=3.2 if big else 2.4, alpha=.8, zorder=5, solid_capstyle="round"); b.plot(*L_.T, color=k, lw=1.7 if big else 1.1, zorder=6, solid_capstyle="round"); b.scatter(*D_.T, s=6 if big else 8, color=k, edgecolor="w", lw=.3, zorder=7); z = L_[-1]; b.scatter(*z, s=26, color=k, edgecolor="w", lw=.7, zorder=8)
    b.plot([z[0] + .0012, .0262], [z[1], LY[l]], color=FAINT, lw=.5, zorder=4, clip_on=False); b.text(.0268, LY[l], l.replace("-", "−"), va="center", fontsize=6.8)
solid(b, np.concatenate(allp), 700, BODYX); b.set(xlim=BX[:2], ylim=BX[2:]); b.set_aspect("auto")
z = P(xyz(np.r_[mr[p0i], 2.5 + (2.5 - mr[p0i]) / 3 + JB[0]]))[0]; b.scatter(*z, s=20, marker="s", color=TEXT, edgecolor="w", lw=.6, zorder=9); b.annotate("$\\pi_0$", z, (10, 1), textcoords="offset points", fontsize=8, ha="center", va="center", zorder=9, path_effects=HALO)
c = n2[ix["it240"]]; b.scatter(*c, s=44, marker="*", color=TOP, edgecolor="w", lw=.5, zorder=8); b.annotate("$\\pi_{\\mathrm{sym}}$", c, (0, 8), textcoords="offset points", fontsize=8, ha="center")
b.plot([-.0235, -.0235, -.0135], [-.0745 + .02 * UP * np.cos(EL), -.0745, -.0745], color=TEXT, lw=.9, solid_joinstyle="miter"); b.text(-.0225, -.0745 + .01 * UP, t("0.02 名", "0.02 places"), va="center", fontsize=6.2); b.text(-.0125, -.0745, t("0.01", "0.01"), va="center", fontsize=6.2)
inv = f.transFigure.inverted().transform
for v in BX[2:]: p0, p1 = inv(a.transData.transform((BX[1], v))), inv(b.transData.transform((BX[0], v))); f.add_artist(plt.Line2D([p0[0], p1[0]], [p0[1], p1[1]], color=GREY, lw=.5))
# ---------------------------------------------------------------- c 换对手后，动作好坏的一致率。七个模型，各十对对手，读数来自 explanation/v16_mahjong_space
import re; VD = HERE.parents[2] / "explanation/v16_mahjong_space"; rd = lambda n: (VD / n).read_bytes().decode("gbk"); NUM = r"(-?[\d.]+) \[(-?[\d.]+), (-?[\d.]+)\]"
PR = {l: [float(m[2]) for m in re.finditer(r"^(L\S+) \S+ " + NUM, rd("direct_v2_pairs.txt"), re.M) if m[1] == l] for l in COL}; MN = {m[1]: [float(m[k]) for k in (2, 3, 4)] for m in re.finditer(r"^(L\S+) .*?平均相关 " + NUM, rd("direct_v2.txt"), re.M)}
assert all(len(v) == 10 for v in PR.values()) and len(MN) == 7 and all(abs(np.mean(PR[l]) - MN[l][0]) < .002 for l in COL); print("一致率", {l: (MN[l], min(PR[l]), max(PR[l])) for l in COL})
c = at(318, 26, 112, 72); jit = np.linspace(-.2, .2, 10)[[0, 5, 2, 8, 4, 9, 1, 6, 3, 7]]
for n_, (l, col) in enumerate(COL.items()):
    y = 6 - n_; c.barh(y, MN[l][0], height=.68, color=col, alpha=.22, lw=0, zorder=1); c.plot([MN[l][0]] * 2, [y - .34, y + .34], color=col, lw=1.3, zorder=2); c.scatter(sorted(PR[l]), y + jit, s=5, color=col, edgecolor="w", lw=.25, zorder=3)
c.axvline(1, color=TEXT, lw=.7, ls=(0, (3, 2)), zorder=0); c.set(xlim=(0, 1.03), ylim=(-.6, 6.6), xticks=[0, .5, 1], yticks=range(7)); c.set_yticklabels([l.replace("-", "−") for l in reversed(COL)], fontsize=6.4); c.tick_params(axis="y", length=0); c.set_xlabel(t("换对手后动作好坏的一致率", "Agreement across opponents"), labelpad=2)
# ---------------------------------------------------------------- b 计分规则在外框上，训练往那边推
# 四个坐标是第一到第四名。外框是标准计分 (3, 1, -1, -3) 的全部排列的凸包，与 a 同一个多面体；一种计分就是框上一个点（从中心沿计分向量走到框面）。
# 框内的线是训练让第一到第四的比例改变了多少，与计分同一组坐标，方向可比；长度单位不同，另给比例尺
import json; LN = list(COL); UT = np.array([json.load(open(HERE.parents[2] / f"server_archives/20261222_v9/3090/configs/v9/{l}.json"))["utility"] for l in LN], float); UT -= UT.mean(1, keepdims=True)
UT *= np.array([min(m / np.sort(u)[::-1][:k].sum() for k, m in ((1, 3), (2, 4), (3, 3))) for u in UT])[:, None]; print("计分落点", dict(zip(LN, UT.round(2).tolist())))
az, el = [np.radians(float(x)) for x in next((v[4:].split(",") for v in sys.argv if v.startswith("view")), (26, 21))]; LEN = 22                       # 1 个框单位 = 100 / LEN 个百分点
e1 = np.array([3, -1, -1, -1]) / 12 ** .5; e2 = np.array([0, 1, 1, -2]) / 6 ** .5; e3 = np.array([0, 1, -1, 0]) / 2 ** .5                              # 上为第一名；e2 朝读者，背离第四名；e3 左右
def pt(p): u, v, w = np.moveaxis(np.asarray(p, float) @ np.stack([e1, e2, e3]).T, -1, 0); x, y = np.cos(az) * w + np.sin(az) * v, np.sin(az) * w - np.cos(az) * v; return np.stack([x, np.cos(el) * u + np.sin(el) * y, np.cos(el) * y - np.sin(el) * u], -1)
d = at(292, 104, 128, 128); d.axis("off"); V4 = np.array(list(permutations((3, 1, -1, -3))), float); X4 = pt(V4); H4 = ConvexHull(X4); F4 = {tuple(np.round(e, 6)) for e in H4.equations}
for i in range(24):
    for j in range(i + 1, 24):
        if abs(((V4[i] - V4[j]) ** 2).sum() - 8) < 1e-9: vis = any(e[2] < 0 for e in F4 if abs(X4[i] @ e[:3] + e[3]) < 1e-4 and abs(X4[j] @ e[:3] + e[3]) < 1e-4); d.plot(*X4[[i, j], :2].T, color="#8b9bb4" if vis else "#c3cddd", lw=.85 if vis else .6, ls="-" if vis else (0, (4, 3)), zorder=3 if vis else 0, solid_capstyle="round")
C4 = FT["C"]; c0 = C4[p0i]; ut = pt(UT); d.plot(ut[:, 0], ut[:, 1], color=GREY, lw=.7, zorder=4)
for jl, (l, k) in enumerate(COL.items()):
    q = steps(l); I = [FN[f"{l}_{v:03d}"] for v in q]; w = 1 / FT["cb"][:, I].std(0).mean(1)[:, None]; co = np.linalg.lstsq(g(q) * w, (C4[I] - c0) * w, rcond=None)[0]; tr = pt(LEN * g(T) @ co); h_ = ut[jl]
    d.plot([0, h_[0]], [0, h_[1]], color=k, lw=.6, ls=(0, (2.5, 2)), alpha=.8, zorder=2); d.scatter(*h_[:2], s=24, marker="^", color=k, edgecolor="w", lw=.5, zorder=6); d.plot(tr[:, 0], tr[:, 1], color="w", lw=2.8, zorder=4, solid_capstyle="round"); d.plot(tr[:, 0], tr[:, 1], color=k, lw=1.5, zorder=5, solid_capstyle="round"); d.scatter(*tr[-1, :2], s=16, color=k, edgecolor="w", lw=.5, zorder=7)
for jl, lab, off, ha in ((0, t("只奖第一", "First only"), (-6, 2), "right"), (3, t("标准", "Standard"), (6, 4), "left"), (6, t("只罚第四", "Fourth only"), (6, -4), "left")): d.annotate(lab, ut[jl, :2], off, textcoords="offset points", ha=ha, va="center", fontsize=6.6, zorder=9, path_effects=HALO, annotation_clip=False)
d.plot([-4.5, -4.5 + .05 * LEN], [-4.4, -4.4], color=TEXT, lw=1, clip_on=False); d.text(-4.5, -4.02, t("5 个百分点", "5 pp"), fontsize=6.2, va="center")
d.scatter(0, 0, s=15, marker="s", color=TEXT, edgecolor="w", lw=.5, zorder=8); d.set(xlim=(-4.7, 4.7), ylim=(-4.7, 4.7)); d.set_aspect("equal")
for x, y, s in ((4, 231, "a"), (284, 231, "b"), (284, 102, "c")): tx(x, y, s, fontsize=9.5, weight="bold")
tag = next(("_" + v[4:].replace(",", "_") for v in sys.argv if v.startswith("view")), ""); n = ("partD_push" if EN else "partD_push_zh") + tag; f.savefig(HERE / f"{n}.png"); tag or f.savefig(HERE / f"{n}.pdf")
