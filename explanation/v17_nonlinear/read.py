"""读 results/*.npz，按规则算非线性、翻转、距离、可行域宽度，写 summary.json 并打印。"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
H = Path(__file__).resolve().parent

def nonlinear(X):
    """X[打法, 桌]。成绩 = 打法平均 + 桌子平均 + 余下。返回（占比, 余下的标准差, 打法平均的标准差, 翻转比例）。"""
    a = X.mean(1, keepdims=True); e = X - a - X.mean(0) + X.mean(); lin = ((a - a.mean())**2).mean(); non = (e**2).mean(); fl = []
    for i in range(len(X)):
        for j in range(i): d = X[i] - X[j]; fl.append(min((d > 1e-5).mean(), (d < -1e-5).mean()))
    return non / max(lin + non, 1e-15), non**.5, lin**.5, float(np.mean(fl))

def widths(v, cs=(0.1,)):
    """可行域整体最宽处，以及离最高点 c 名以内最宽处。对手之间怎么分的平面上量。"""
    n = v.shape[1]; B = np.linalg.svd(np.ones((1, n - 1)))[2][1:]; h = (v[:, 1:] - v[:, 1:].mean(1, keepdims=True)) @ B.T; X = np.c_[v[:, 0] - v[:, 0].min(), h]
    U = np.array([[1.]]) if n == 3 else np.c_[np.cos(np.arange(12) * np.pi / 12), np.sin(np.arange(12) * np.pi / 12)]
    full = max(np.ptp(h @ u) for u in U); E = ConvexHull(X, qhull_options="QJ").equations; out = [full]
    for c in cs:
        A = np.r_[E[:, :-1], [np.r_[1, 0 * U[0]]]]; b = np.r_[-E[:, -1], c]; f = lambda d: linprog(d, A, b, bounds=(None, None), method="highs").fun
        out.append(max(-f(-np.r_[0, u]) - f(np.r_[0, u]) for u in U))
    return out

def row(f):
    z = np.load(f); ru = json.loads(str(z["rules"])); n = ru["n"]; half = (n - 1) / 2; V = z["V"] * half; best = z["best"] * half; d = best - V[5]
    s, non, lin, fl = nonlinear(V[:5]); s2, non2, lin2, fl2 = nonlinear(np.r_[V[:5], V[6:]]); w = widths(z["body"][0][:, :n])
    return dict(rule=f.stem, **ru, dist=d.mean(), dist_max=d.max(), dist_best_single=(best - V).mean(1).min(), share=s, non=non, lin=lin, flip=fl,
                share_br=s2, non_br=non2, lin_br=lin2, flip_br=fl2, width=w[0], top=w[1], hit_eq=z["hit"][5].mean(), hit_br=z["hit"][6:].mean())

if __name__ == "__main__":
    R = [row(f) for f in sorted((H / "results").glob("*.npz"))]; json.dump(R, open(H / "summary.json", "w"), indent=0, default=float)
    print("规则 | 距离 最大 单一最好 | 占比 余下 实力 翻转 | 加针对打法后 占比 余下 翻转 | 全宽 顶宽 | 打人 均衡 应对")
    for r in R:
        if not sys.argv[1:] or r["rule"].startswith(tuple(sys.argv[1:])):
            print(f"{r['rule']:22s}| {r['dist']:.4f} {r['dist_max']:.3f} {r['dist_best_single']:.4f} | {r['share']:5.1%} {r['non']:.4f} {r['lin']:.4f} {r['flip']:5.1%} | {r['share_br']:5.1%} {r['non_br']:.4f} {r['flip_br']:5.1%} | {r['width']:.2f} {r['top']:.2f} | {r['hit_eq']:.0%} {r['hit_br']:.0%}")
