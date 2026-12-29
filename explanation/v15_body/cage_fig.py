"""小游戏的决策空间。外框：名次排列的凸包，只由人数决定。里面的实体：其余各家照均衡打时，一家任意打能到的全部结果，由规则倒推。等距投影，不拉伸任何一根轴。"""
from pathlib import Path; from itertools import permutations
import numpy as np, matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.collections import PolyCollection, LineCollection; from scipy.spatial import ConvexHull
H = Path(__file__).resolve().parent; INK, QUIET = '#20333b', '#5b6870'; mpl.rcParams.update({'font.family': 'Microsoft YaHei', 'text.color': INK, 'axes.unicode_minus': False})
B4 = np.array([[1, -.5, -.5], [0, 3**.5/2, -3**.5/2]]) * (2/3)**.5; UP = (4/3)**.5
def xyz(V): V = np.asarray(V)[:, :4]; return np.c_[(V[:, 1:] - 2.5) @ B4.T, -(V[:, 0] - 2.5) * UP]
AZ, EL = np.radians(-62), np.radians(24)
R = np.array([[-np.sin(AZ), np.cos(AZ), 0], [-np.sin(EL)*np.cos(AZ), -np.sin(EL)*np.sin(AZ), np.cos(EL)], [np.cos(EL)*np.cos(AZ), np.cos(EL)*np.sin(AZ), np.sin(EL)]])   # 右、上、朝向读者
def merged(X):                                                           # 凸包的面，共面三角形合并
    h = ConvexHull(X); g = {}
    for s, e in zip(h.simplices, h.equations): g.setdefault(tuple(np.round(e, 4)), set()).update(s)
    F = []
    for e, s in g.items():
        s = np.array(list(s)); nrm = np.array(e[:3]); c = X[s].mean(0); u = X[s[0]] - c; u /= np.linalg.norm(u); v = np.cross(nrm, u); F.append((s[np.argsort(np.arctan2((X[s]-c) @ v, (X[s]-c) @ u))], nrm))
    return F
CAGE = xyz(np.array(list(permutations([1., 2, 3, 4])))); CF = merged(CAGE)
def cage(a, front):
    E = {}
    for s, nrm in CF:
        for i, j in zip(s, np.roll(s, -1)): E.setdefault((min(i, j), max(i, j)), []).append(nrm @ R[2])
    P = CAGE @ R.T
    for (i, j), v in E.items():
        f = max(v) > 1e-9
        if f == front: a.plot(*P[[i, j], :2].T, color='#8fa0a9' if f else '#cdd5d9', lw=1. if f else .8, ls='-' if f else (0, (4, 3)), zorder=6 if f else 1, solid_capstyle='round')
C1, C2, C3 = [np.array(mpl.colors.to_rgb(c)) for c in ('#eda47c', '#8fbcd8', '#e9d08f')]           # 吃亏最多的是下家、对家、上家
def level(X, z):                                                          # 水平截面
    h = ConvexHull(X); p = []
    for s in h.simplices:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = X[s[i]], X[s[j]]
            if (a[2] - z) * (b[2] - z) < 0: p.append(a + (b - a) * (z - a[2]) / (b[2] - a[2]))
    p = np.array(p); q = ConvexHull(p[:, :2]).vertices; return p[np.r_[q, q[0]]]
def body(a, V, centre=True):
    X = np.vstack([xyz(V), [[0, 0, 0]]]) if centre else xyz(V); L = np.array([-.55, .5, .67]); L /= np.linalg.norm(L); h = ConvexHull(X); P = X @ R.T
    # 顶点法线插值，面片再细分，得到平滑明暗
    vn = np.zeros_like(X); t = X[h.simplices]; ar = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)
    for s, e, w in zip(h.simplices, h.equations, ar): vn[s] += e[:3] * w
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12; polys, cols = [], []; m = 6
    for s, e in zip(h.simplices, h.equations):
        if e[:3] @ R[2] <= 0: continue
        g = np.array([[i, j, m-i-j] for i in range(m+1) for j in range(m+1-i)]) / m; ix = {(int(round(b[0]*m)), int(round(b[1]*m))): k for k, b in enumerate(g)}; pt = g @ X[s]; nn = g @ vn[s]
        for i in range(m):
            for j in range(m - i):
                for tr in ([(i, j), (i+1, j), (i, j+1)], [(i+1, j), (i+1, j+1), (i, j+1)] if i + j < m - 1 else None):
                    if tr is None: continue
                    k = [ix[q] for q in tr]; c = pt[k].mean(0); nrm = .65 * e[:3] + .35 * nn[k].mean(0); nrm /= np.linalg.norm(nrm); w = np.maximum(c[:2] @ B4, 0) ** 1.5; tone = np.array([C1, C2, C3])
                    mean = tone.mean(0) * .35 + .65; sat = min(1, np.hypot(*c[:2]) / .55); base = mean * (1 - sat) + sat * (w @ tone / (w.sum() + 1e-9)); lit = (nrm @ R.T) @ L; col = np.clip(base * (.80 + .24 * max(lit, -.2)) + .07 * max(lit, 0) ** 12, 0, 1)
                    polys.append((pt[k] @ R.T)[:, :2]); cols.append(col)
    a.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=cols, linewidths=.35, zorder=3))
    z0, z1 = X[:, 2].min(), X[:, 2].max()
    for z in [k * .25 for k in range(-8, 9) if (k or not centre) and z0 + .01 < k * .25 < z1 - .01]:
        p = level(X, z); q = p @ R.T; nh = p[:, :2] - p[:-1, :2].mean(0); vis = nh @ R[2, :2] > 0
        d = np.where(vis[:, None], q[:, :2], np.nan); a.plot(*d.T, color='#7d5a48', lw=.5, alpha=.55, zorder=4)
    a.plot(0, 0, 'o', ms=4.2, color=INK, zorder=8)
def stage(a, r=2.45): a.set_xlim(-r, r); a.set_ylim(-r, r); a.set_aspect('equal'); a.axis('off')
def tag(a, p, t, **k): q = np.array(p) @ R.T; a.text(q[0], q[1], t, fontsize=9.5, color=QUIET, ha='center', va='center', zorder=9, **k)
def flat(a, name, n):                                                     # 两人是线段，三人是六边形
    V = np.load(H / f'results/cage_{name}.npz')['V'][:, :n]; c = (n + 1) / 2; f = (lambda v: np.c_[v[:, 0] * 0, -(v[:, 0] - c) * 2 ** .5]) if n == 2 else (lambda v: np.c_[(v[:, 1] - v[:, 2]) / 2 ** .5, -(v[:, 0] - c) * 1.5 ** .5])
    G = f(np.array(list(permutations(range(1, n + 1))), float)); X = np.vstack([f(V), [[0, 0]]])
    if n == 2: a.plot([0, 0], [G[:, 1].min(), G[:, 1].max()], color='#8fa0a9', lw=1, marker='_', ms=9); a.plot([0, 0], [X[:, 1].min(), 0], color='#d99a76', lw=5, solid_capstyle='butt')
    else:
        q = ConvexHull(G).vertices; a.add_patch(plt.Polygon(G[q], fc='none', ec='#8fa0a9', lw=1)); q = ConvexHull(X).vertices; a.add_patch(plt.Polygon(X[q], fc='#f3cdb5', ec='#b9805f', lw=.8))
    a.plot(0, 0, 'o', ms=3.6, color=INK, zorder=8)
if __name__ == '__main__':
    F = plt.figure(figsize=(12, 7.3))
    F.text(.018, .955, 'a', fontsize=14, weight='bold'); F.text(.04, .957, '人数决定外框', fontsize=12.5); F.text(.018, .625, 'b', fontsize=14, weight='bold'); F.text(.04, .627, '规则决定里面能填多少（四人）', fontsize=12.5)
    for i, (k, n, t) in enumerate([('race2', 2, '两人，能打对方'), ('race3', 3, '三人，互不接触'), ('race3_target', 3, '三人，能选打谁')]):
        a = F.add_axes([.005 + i * .332, .675, .328, .235]); a.set_xlim(-2.6, 2.6); a.set_ylim(-1.5, 1.5); a.set_aspect('equal'); a.axis('off'); flat(a, k, n); a.set_title(t, fontsize=11.5, pad=5)
        if i == 0: a.text(.16, .72, '自己总赢', fontsize=9.5, color=QUIET, va='center'); a.text(.16, -.72, '自己总输', fontsize=9.5, color=QUIET, va='center'); a.text(-.16, .0, '势均力敌', fontsize=9.5, color=QUIET, va='center', ha='right')
        if i == 1: a.text(-1.5, 0, '上家\n吃亏', fontsize=9.5, color=QUIET, ha='right', va='center'); a.text(1.5, 0, '下家\n吃亏', fontsize=9.5, color=QUIET, va='center')
    for i, (k, t) in enumerate([('race4', '互不接触'), ('race4_dealin', '失手会送分'), ('race4_target', '能选打谁')]):
        a = F.add_axes([.005 + i * .332, .035, .328, .54]); stage(a, 2.42); cage(a, False); body(a, np.load(H / f'results/fine_{k}.npz')['V']); cage(a, True); a.set_title(t, fontsize=11.5, pad=0)
        if i == 0:
            tag(a, (0, 0, 1.73), '自己第一'); tag(a, (0, 0, -1.73), '自己末位')
            for nme, an in (('下家吃亏', 0), ('对家吃亏（背面）', 120), ('上家吃亏', 240)): tag(a, (1.62 * np.cos(np.radians(an)), 1.62 * np.sin(np.radians(an)), 0), nme)
    F.savefig(H / 'cage_zh.png', dpi=170, facecolor='white')
