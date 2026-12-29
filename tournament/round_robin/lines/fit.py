"""与主循环赛合并拟合 Elo，读各快照的名次分布和打法。误差按牌山整组重抽。"""
import os, sys, json, itertools, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[2]; sys.path.insert(0, str(H.parent / "analysis"))
from elo import bt
import schedule as S
sys.stdout.reconfigure(encoding="utf-8")
n = 87; N = S.NAMES; ix = {a: i for i, a in enumerate(N)}; P = list(itertools.permutations(range(4), 2))
rng = np.random.default_rng(3); BOOT = 100
def load(p):
    z = np.load(p); q = z["seats"][::4].astype(int); W = len(q); r = z["rank"].reshape(W, 4, 4)
    rk = np.stack([np.stack([r[:, k, (m - k) % 4] for k in range(4)], 1) for m in range(4)], 1)
    idx = np.stack([q[:, a] * n + q[:, b] for a, b in P], 1); w = np.stack([(rk[:, a] < rk[:, b]).sum(1) for a, b in P], 1).astype(float)
    c = np.stack([(rk == k).sum(2) for k in range(4)], 2).astype(float)
    f = z["seats"].ravel().astype(int); h = np.repeat(z["rounds"][:, 0], 4)
    sty = np.stack([np.bincount(f, z["stats"].reshape(-1, 14)[:, k], n) for k in (4, 0, 9)], 1) / np.maximum(np.bincount(f, h, n), 1)[:, None]
    return q, idx, w, c, sty
D = [load(Path(os.getenv("ELO_GAMES_NPZ", ROOT / "runs/round_robin/games.npz"))), load(Path(os.getenv("ELO_LINES_NPZ", ROOT / "runs/round_robin_lines/games.npz")))]
def one(boot):
    M = np.zeros((n, n)); C = []
    for q, idx, w, c, _ in D:
        g = rng.poisson(1, len(q)).astype(float) if boot else np.ones(len(q))
        M += np.bincount(idx.ravel(), (w * g[:, None]).ravel(), n * n).reshape(n, n)
        C.append(np.stack([np.bincount(q.ravel(), (c[:, :, k] * g[:, None]).ravel(), n) for k in range(4)], 1))
    e = bt(M); C = np.concatenate([C[0][:39], C[1][39:]]); return 1500 + e - e[ix["pi0"]], C / C.sum(1, keepdims=True)
e, C = one(False); bs = [one(True) for _ in range(BOOT)]; eb = np.array([b[0] for b in bs]); cb = np.array([b[1] for b in bs])
sty = np.concatenate([D[0][4][:39], D[1][4][39:]])
U = {l: np.array(S.v9_utility(ROOT, l)) for l in S.LINES}
np.savez(H / "fit.npz", e=e, eb=eb, C=C, cb=cb, sty=sty, names=N)
d = eb - eb[:, [ix["pi0"]]]
for l in S.LINES:
    print("\n" + l, " 轮  Elo ±   避四% ±  一位%  放铳%  和牌%  副露%  自己计分x100 ±")
    for t in [0] + list(range(10, 201, 10)):
        i = ix["pi0"] if t == 0 else ix[f"{l}_{t:03d}"]; u = cb[:, i] @ U[l]
        print(f"{t:4d} {e[i]:7.1f} {d[:, i].std():.1f}  {100-100*C[i,3]:.2f} {100*cb[:,i,3].std():.2f}  {100*C[i,0]:.2f}  {100*sty[i,0]:.2f}  {100*sty[i,1]:.2f}  {100*sty[i,2]:.2f}  {100*C[i]@U[l]:6.2f} {100*u.std():.2f}")
# 新旧两批能否接上：旧时点放在新时点之间，看平滑后的残差
x = np.array([0] + list(range(10, 201, 10)));
for deg in (3, 4, 5):
    X = np.vander(np.log1p(x / 10), deg + 1); out = []
    for l in S.LINES:
        I = [ix["pi0"]] + [ix[f"{l}_{t:03d}"] for t in x[1:]]
        for y, yb in ((e, d), (100 - 100 * C[:, 3], -100 * cb[:, :, 3])):
            s = np.maximum(yb[:, I].std(0), .1); b = np.linalg.lstsq(X / s[:, None], y[I] / s, rcond=None)[0]; r = (y[I] - X @ b) / s
            out.append(f"{l}: chi2 {(r**2).sum():.1f}/{len(x)-deg-1}, 旧点平均残差 {(y[I]-X@b)[[5,10,15,20]].mean():+.2f}")
    print("\n次数", deg, *out, sep="\n ")
