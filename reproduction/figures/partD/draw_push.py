"""Figure 5. Run python draw_push.py en for English, python draw_push.py for Chinese.
The three panels use outcomes by seat, changes in rank frequency, and grouped
relative move values. Preview another angle for b with view26,21."""
import sys; from pathlib import Path; from itertools import permutations; import numpy as np, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt; from scipy.spatial import ConvexHull; import matplotlib.patheffects as pe
OUT = Path(__file__).resolve().parent
HERE = OUT
sys.dont_write_bytecode = True
TEXT, GREY, FAINT = "#1b2440", "#7d88a3", "#b4bccd"
COL = {"L-3": "#ff5a2c", "L-2": "#ff9427", "L-1": "#ffc526", "L0": "#2fc98b", "L+1": "#12b9cb", "L+2": "#4c9bff", "L+3": "#6a63f0"}
TOP = "#f0287f"; HEAT = ["#ffffff", "#d3f8e6", "#7fe8cf", "#2fcfc0"]
EN = "en" in sys.argv
t = lambda zh,en: en if EN else zh
mpl.rcParams.update({"font.family": "Arial" if EN else "Microsoft YaHei", "mathtext.fontset": "stix", "font.size": 7.2, "text.color": TEXT, "axes.edgecolor": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 2, "ytick.major.pad": 2, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True})
ix = {a: i for i, a in enumerate(np.load(HERE / "fit.npz")["names"][:39])}
C = np.load(HERE / "cage_models.npz"); own, opp, se = C["own"], C["opp"], C["se"]
UP = 2 / 3 ** .5; A3 = np.radians([-30, 90, 210]); B3 = np.stack([np.cos(A3), np.sin(A3)]) * (2 / 3) ** .5                 # 三家各朝一个方向，等距
def xyz(v): v = np.atleast_2d(v) - 2.5; o = v[:, 1:] - v[:, 1:].mean(1, keepdims=True); return np.c_[o @ B3.T, -v[:, 0] * UP]
AZ, EL = np.radians(6), np.radians(14); cr = np.array([np.cos(AZ), np.sin(AZ), 0]); dn = np.array([-np.sin(AZ) * np.cos(EL), np.cos(AZ) * np.cos(EL), -np.sin(EL)]); up = np.cross(cr, dn); P = lambda x: np.atleast_2d(x) @ np.stack([cr, up]).T
pts = xyz(np.c_[own, 2.5 + (2.5 - own)[:, None] / 3 + opp]); h = 2.5 - own; far = lambda g: xyz(np.array([np.r_[2.5 - g, 2.5 + g * np.eye(3)[k]] for k in range(3)]))      # 得失 g 全由第 k 家承担
W, H = 448, 238; f = plt.figure(figsize=(W / 72, H / 72), dpi=400); at = lambda x, y, a, b: f.add_axes([x / W, y / H, a / W, b / H]); tx = lambda x, y, s, **k: f.text(x / W, y / H, s, **{"va": "center", **k}); HALO = [pe.withStroke(linewidth=2, foreground="w")]
# ---------------------------------------------------------------- a 笼子
a = at(0, 60, 112, 112); a.axis("off"); V = np.array(list(permutations((1, 2, 3, 4))), float); X = xyz(V); q = P(X); hull = ConvexHull(X); fs = {tuple(np.round(e, 6)) for e in hull.equations}
for i in range(24):
    for j in range(i + 1, 24):
        if abs(((V[i] - V[j]) ** 2).sum() - 2) < 1e-9: vis = any(np.dot(e[:3], dn) < 0 for e in fs if abs(X[i] @ e[:3] + e[3]) < 1e-4 and abs(X[j] @ e[:3] + e[3]) < 1e-4); a.plot(*q[[i, j]].T, color="#8c9db6" if vis else "#c5cfdf", lw=.73 if vis else .52, ls="-" if vis else (0, (4, 3)), zorder=3 if vis else 0, solid_capstyle="round")
n2 = P(pts); hv2 = n2[ConvexHull(n2).vertices]; a.fill(*hv2.T, color="#00a9a5", lw=0, zorder=5); BX = (-.026, .026, -.083, .060); a.add_patch(plt.Rectangle((BX[0], BX[2]), BX[1] - BX[0], BX[3] - BX[2], fill=False, ec=TEXT, lw=.5, zorder=6))      # 针按真实大小画，方框就是右边放大的范围
a.set(xlim=(-2.35, 2.35), ylim=(-2.35, 2.35)); a.set_aspect("equal")
# ---------------------------------------------------------------- a 放大的针，实体，横向另行拉宽，两把比例尺
def solid(ax, X, n, ext):                                                      # 凸体的柔光渲染
    # Render short bands to avoid allocating an image x hull faces array in memory.
    from scipy.ndimage import gaussian_filter
    hull = ConvexHull(X)
    A, c0 = hull.equations[:, :3], -hull.equations[:, 3]
    nd=A@dn
    F,G = nd < -1e-9, nd > 1e-9
    xx=np.linspace(ext[0],ext[1],n)
    yy=np.linspace(ext[2],ext[3],int(n*(ext[3]-ext[2])/(ext[1]-ext[0])))
    rgba=np.zeros((len(yy),n,4))
    light=np.array([-.55,-.6,.6])
    light/=np.linalg.norm(light)
    hv=light-dn
    hv/=np.linalg.norm(hv)
    base=np.array([.45,.87,.82])
    for pos in range(0,len(yy),28):
        band=slice(pos,pos+28)
        gx,gy=np.meshgrid(xx,yy[band])
        o=gx[...,None]*cr+gy[...,None]*up
        k=(c0[F]-o@A[F].T)/nd[F]
        ti=k.max(-1)
        hit=ti<((c0[G]-o@A[G].T)/nd[G]).min(-1)
        normals=np.exp((k-ti[...,None])/.006)@A[F]
        normals/=np.linalg.norm(normals,axis=-1,keepdims=True)
        rgb=base*(.82+.26*np.clip(normals@light,0,1))[...,None]+.25*np.clip(normals@hv,0,1)[...,None]**24
        rgba[band,:,:3]=np.clip(rgb,0,1)
        rgba[band,:,3]=hit
    rgba[:,:,3]=np.clip(gaussian_filter(rgba[:,:,3],.8),0.,1.)
    ax.imshow(rgba,extent=ext,origin="lower",zorder=3,interpolation="bilinear")
hb, wb = 204, 112; b = at(124, 16, wb, hb); b.set(xticks=[], yticks=[]); [x.set(visible=True, color="#607388", linewidth=.5) for x in b.spines.values()]; BODYX = (BX[0], BX[1], n2[:, 1].min() - .008, n2[:, 1].max() + .004); b.set(xlim=BX[:2], ylim=BX[2:]); b.set_aspect("auto"); b.scatter(*n2.T, s=2.2, color="#4fa9a2", lw=0, zorder=4)
# 训练轨迹。高度用线内加密赛的合并读数，横向用循环赛（误差小）和新快照（误差大）按误差加权。横向误差大，七条线合起来估一个共同起点，每条线只留一个随 log 轮数的趋势
FT = np.load(HERE / "fit.npz"); FN = {a: i for i, a in enumerate(FT["names"])}; mr = 2.5 + (FT["C"] @ np.arange(1, 5) - 2.5) * np.where(np.arange(87) < 39, 1, 39 / 38); PT = np.load(HERE / "path.npz"); oo, ss = np.r_[opp, PT["opp"]], np.r_[se, PT["se"]]; p0i = FN["pi0"]; g = lambda q: np.stack([np.log1p(np.asarray(q) / 10) ** k for k in (1, 2)], 1); T = np.arange(0, 201, 2); LY = {"L0": .0365, "L-1": .0245, "L+1": .0125, "L-2": .0005, "L+2": -.0165, "L-3": -.030, "L+3": -.070}
steps = lambda l: np.arange(10, 201, 10) if l in ("L-3", "L0", "L+3") else np.arange(50, 201, 50); JR = [(p0i, 0, 0)] + [(FN[f"{l}_{v:03d}"], j, np.log1p(v / 10)) for j, l in enumerate(COL) for v in steps(l)]; JX = np.zeros((len(JR), 8)); JX[:, 0] = 1
for n_, (_, j, v) in enumerate(JR): JX[n_, 1 + j] = v
JI = [x[0] for x in JR]; w = 1 / ss[JI].mean(1, keepdims=True); JB = np.linalg.lstsq(JX * w, oo[JI] * w, rcond=None)[0]; rs = (oo[JI] - JX @ JB) * w; cv = np.linalg.inv((JX * w).T @ (JX * w)); print("横向残差/误差 均方根 %.2f" % (rs ** 2).mean() ** .5, "终点横移/误差", [round(float(np.linalg.norm(JB[1 + j]) / (2 * cv[1 + j, 1 + j]) ** .5), 1) for j in range(7)])
allp = [pts]
for jl, (l, k) in enumerate(COL.items()):
    big = l in ("L-3", "L0", "L+3"); q = np.arange(10, 201, 10) if big else np.arange(50, 201, 50); I = [FN[f"{l}_{v:03d}"] for v in q]; G = g(q); fo = np.linalg.lstsq(G, mr[I] - mr[p0i], rcond=None)[0];
    def at3(v): o = mr[p0i] + g(v) @ fo; x = xyz(np.c_[o, 2.5 + (2.5 - o)[:, None] / 3 + JB[0] + np.log1p(np.asarray(v) / 10)[:, None] * JB[1 + jl]]); allp.append(x); return P(x)
    L_, D_ = at3(T), at3(q); b.plot(*L_.T, color="w", lw=2.87 if big else 2.12, alpha=.8, zorder=5, solid_capstyle="round"); b.plot(*L_.T, color=k, lw=1.5 if big else 1.04, zorder=6, solid_capstyle="round"); b.scatter(*D_.T, s=4.6 if big else 6.4, color=k, edgecolor="w", lw=.24, zorder=7); z = L_[-1]; b.scatter(*z, s=19.5, color=k, edgecolor="w", lw=.55, zorder=8)
    b.plot([z[0] + .0012, .0259], [z[1], LY[l]], color="#91a5bd", alpha=.77, lw=.43, zorder=4, clip_on=False); b.text(.0275, LY[l], "$\\theta$ = " + {"0": "0"}.get(l[1:], l[1:].replace("-", "−").replace("+", "")), va="center", fontsize=6.7)
solid(b, np.concatenate(allp), 700, BODYX); b.set(xlim=BX[:2], ylim=BX[2:]); b.set_aspect("auto")
z = P(xyz(np.r_[mr[p0i], 2.5 + (2.5 - mr[p0i]) / 3 + JB[0]]))[0]; b.scatter(*z, s=9, marker="s", color=TEXT, edgecolor="w", lw=.45, zorder=9); b.annotate("$\\pi_0$", z, (9.6, 2.1), textcoords="offset points", fontsize=7.6, ha="center", va="center", zorder=9, path_effects=HALO)
c = n2[ix["it240"]]; b.scatter(*c, s=41, marker="*", color=TOP, edgecolor="w", lw=.5, zorder=8); b.annotate("$\\pi_{\\mathrm{sym}}$", c, (0, 7.5), textcoords="offset points", fontsize=7.7, ha="center")
b.plot([-.0235, -.0235, -.0135], [-.0745 + .02 * UP * np.cos(EL), -.0745, -.0745], color=TEXT, lw=.77, solid_joinstyle="miter"); b.text(-.0225, -.0745 + .01 * UP, t("0.02 名", "0.02 places"), va="center", fontsize=6.4); b.text(-.0125, -.0745, t("0.01", "0.01"), va="center", fontsize=6.4)
inv = f.transFigure.inverted().transform
for v in BX[2:]: p0, p1 = inv(a.transData.transform((BX[1], v))), inv(b.transData.transform((BX[0], v))); f.add_artist(plt.Line2D([p0[0], p1[0]], [p0[1], p1[1]], color=GREY, lw=.43, alpha=.82))
# ---------------------------------------------------------------- c 五种对手各自的点和拟合线（prepare_lines.py）。点由大到小套着画，重合时是同心环
LQ = np.load(HERE / "lines.npz"); c = at(319.5, 24.5, 76, 76); OC = [COL["L-3"], COL["L0"], COL["L+3"], "#ff5c9e", "#3b4a66"]; ON = t(["冒险", "普通", "求稳", "副露", "门清"], ["Bold", "Standard", "Safe", "Calling", "Closed"]); XL = np.array([-.42, .42]); XX = np.sign(np.linspace(-1, 1, 201)) * np.linspace(-1, 1, 201) ** 2 * .42; sq = (lambda v: np.sign(v) * np.abs(v) ** .5, lambda v: np.sign(v) * np.asarray(v) ** 2); c.set_xscale("function", functions=sq); c.set_yscale("function", functions=sq)      # 平方根刻度，拉开小差距
for k in range(5):
    x, y = LQ["x"][:, k], LQ["y"][:, k]; w = LQ["n"]; b0 = (w * y).sum() / w.sum() - LQ["slope"][k] * (w * x).sum() / w.sum(); c.plot(XX, b0 + LQ["slope"][k] * XX, color=OC[k], lw=(2.3, 1.82, 1.35, .85, .36)[k], solid_capstyle="butt", zorder=1 + k * .1)
    c.scatter(x, y, s=(24, 16, 10, 5, 1.9)[k], color=OC[k], edgecolor="w", lw=.21, zorder=3 + k * .1); yy = .84 - .17 * k; c.scatter(1.125, yy, s=13, color=OC[k], lw=0, clip_on=False, transform=c.transAxes); c.text(1.19, yy, ON[k], va="center", fontsize=6.7, transform=c.transAxes)
c.text(.066, .895, r"$\rho$ = 0.98", fontsize=7, va="center", transform=c.transAxes); print("R2", LQ["r2"], "斜率", LQ["slope"]); assert LQ["r2"].min() > .99
c.set(xlim=XL, ylim=XL, xticks=[-.3, -.05, .05, .3], yticks=[-.3, -.05, .05, .3]); c.set_xticklabels(["−0.3", "−0.05", "0.05", "0.3"]); c.set_yticklabels(["−0.3", "−0.05", "0.05", "0.3"]); c.set_xlabel(t("动作价值，另外四种对手", "Mean over the other four"), labelpad=2.1); c.set_ylabel(t("动作价值，这种对手", "Value against one type"), labelpad=3.3)
# ---------------------------------------------------------------- b 计分规则在外框上，训练往那边推
# 四个坐标是第一到第四名。外框是标准计分 (3, 1, -1, -3) 的全部排列的凸包，与 a 同一个多面体；一种计分就是框上一个点（从中心沿计分向量走到框面）。
# 框内的线是训练让第一到第四的比例改变了多少，与计分同一组坐标，方向可比；长度单位不同，另给比例尺
import json
LN = list(COL)
values = json.loads((HERE / "utility.json").read_text())
UT = np.array([values[l] for l in LN], float)
UT -= UT.mean(1, keepdims=True)
UT *= np.array([min(m / np.sort(u)[::-1][:k].sum() for k, m in ((1, 3), (2, 4), (3, 3))) for u in UT])[:, None]; print("计分落点", dict(zip(LN, UT.round(2).tolist())))
az, el = [np.radians(float(x)) for x in next((v[4:].split(",") for v in sys.argv if v.startswith("view")), (26, 21))]; LEN = 23.5                       # 1 个框单位 = 100 / LEN 个百分点
e1 = np.array([3, -1, -1, -1]) / 12 ** .5; e2 = np.array([0, 1, 1, -2]) / 6 ** .5; e3 = np.array([0, 1, -1, 0]) / 2 ** .5                              # 上为第一名；e2 朝读者，背离第四名；e3 左右
def pt(p): u, v, w = np.moveaxis(np.asarray(p, float) @ np.stack([e1, e2, e3]).T, -1, 0); x, y = np.cos(az) * w + np.sin(az) * v, np.sin(az) * w - np.cos(az) * v; return np.stack([x, np.cos(el) * u + np.sin(el) * y, np.cos(el) * y - np.sin(el) * u], -1)
d = at(289, 104, 128, 128); d.axis("off"); V4 = np.array(list(permutations((3, 1, -1, -3))), float); X4 = pt(V4); H4 = ConvexHull(X4); F4 = {tuple(np.round(e, 6)) for e in H4.equations}
for i in range(24):
    for j in range(i + 1, 24):
        if abs(((V4[i] - V4[j]) ** 2).sum() - 8) < 1e-9: vis = any(e[2] < 0 for e in F4 if abs(X4[i] @ e[:3] + e[3]) < 1e-4 and abs(X4[j] @ e[:3] + e[3]) < 1e-4); d.plot(*X4[[i, j], :2].T, color="#8c9db6" if vis else "#c5cfdf", lw=.73 if vis else .52, ls="-" if vis else (0, (4, 3)), zorder=3 if vis else 0, solid_capstyle="round")
C4 = FT["C"]; c0 = C4[p0i]; ut = pt(UT); d.plot(ut[:, 0], ut[:, 1], color=GREY, lw=.7, zorder=4)
for jl, (l, k) in enumerate(COL.items()):
    q = steps(l); I = [FN[f"{l}_{v:03d}"] for v in q]; w = 1 / FT["cb"][:, I].std(0).mean(1)[:, None]; co = np.linalg.lstsq(g(q) * w, (C4[I] - c0) * w, rcond=None)[0]; tr = pt(LEN * g(T) @ co); h_ = ut[jl]
    d.plot([0, h_[0]], [0, h_[1]], color=k, lw=.6, ls=(0, (2.5, 2)), alpha=.8, zorder=2); d.scatter(*h_[:2], s=20, marker="^", color=k, edgecolor="w", lw=.5, zorder=6); d.plot(tr[:, 0], tr[:, 1], color="w", lw=2.34, zorder=4, solid_capstyle="round"); d.plot(tr[:, 0], tr[:, 1], color=k, lw=1.31, zorder=5, solid_capstyle="round"); d.scatter(*tr[-1, :2], s=10.5, color=k, edgecolor="w", lw=.39, zorder=7)
# Keep the labels off the edges of the solid. Leads end at the score triangles.
for jl,lab,off,ha in (
    (0,t("只奖第一","Only first\nrewarded"),(-42,1),"right"),
    (3,t("标准","Standard"),(19,12),"left"),
    (6,t("只罚第四","Only fourth\npenalized"),(35,-9),"left")):
    d.annotate(lab,ut[jl,:2],off,textcoords="offset points",ha=ha,va="center",
        fontsize=6.65,linespacing=1.08,multialignment="center",zorder=9,annotation_clip=False,path_effects=HALO,
        arrowprops=dict(arrowstyle="-",color=GREY,lw=.49,shrinkA=1.9,shrinkB=3.25))
sx = -4.65 if EN else -5.45
d.plot([sx,sx+.05*LEN],[-3.90,-3.90],color=TEXT,lw=.78,clip_on=False)
d.text(sx,-3.49,t("5 个百分点","5 pp"),fontsize=6.4,va="center")
d.scatter(0, 0, s=9.5, marker="s", color=TEXT, edgecolor="w", lw=.36, zorder=8); d.set(xlim=(-4.7, 4.7), ylim=(-4.7, 4.7)); d.set_aspect("equal")
for x, y, s in ((4, 230, "a"), (284, 230, "b"), (284, 102, "c")): tx(x, y, s, fontsize=9.5, weight="bold")
for sp in c.spines.values():
    sp.set_linewidth(.52)
    sp.set_color("#8495ab")
c.tick_params(axis="both",labelsize=6.4,width=.5,color="#8495ab",labelcolor=TEXT)
c.xaxis.label.set_fontsize(7.0)
c.yaxis.label.set_fontsize(7.0)
f.canvas.draw()
r=f.canvas.get_renderer()
seen=[]
for obj in f.findobj(mpl.text.Text):
    if not obj.get_text().strip() or not obj.get_visible(): continue
    rect=obj.get_window_extent(r)
    if rect.x0 < -1 or rect.x1>f.bbox.width+1 or rect.y0< -1 or rect.y1>f.bbox.height+1:
        print("outside",obj.get_text())
    for label,z in seen:
        if min(rect.x1,z.x1)-max(rect.x0,z.x0)>2 and min(rect.y1,z.y1)-max(rect.y0,z.y0)>4:
            print("overlap",label,obj.get_text())
    seen.append((obj.get_text(),rect))
tag = next(("_"+s[4:].replace(",","_") for s in sys.argv if s.startswith("view")), "")
name=("partD_push" if EN else "partD_push_zh")+tag
f.savefig(OUT/f"{name}.png", facecolor="white")
if not tag:
    f.savefig(OUT/f"{name}.pdf", facecolor="white")
