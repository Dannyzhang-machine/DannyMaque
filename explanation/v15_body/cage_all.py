"""全部规则（与 v11 群体实验相同的 51 个）在天然坐标里的形状。主指标先定：形状占名次边界的比例，开 n-1 次方换成长度比例，对 R²。"""
from cage import *; from sweep import groups; from scipy.spatial import ConvexHull; from itertools import permutations
def frame(n): return np.linalg.svd(np.ones((1, n)))[2][1:].T
def size(V, n):
    if n == 2: return np.ptp(V[:, 0]) / 1.
    F = frame(n); vol = lambda X: ConvexHull(X @ F, qhull_options="QJ").volume
    return (vol(V[:, :n]) / vol(np.array(list(permutations(range(1, n + 1))), float))) ** (1 / (n - 1))
def dirs(n):
    if n == 2: return directions(2)
    W = directions(n, 12); return W[np.arange(len(W)) % 2 == 0]
if __name__ == "__main__":
    a, m = map(int, sys.argv[1:]); R = {k: v for gr in groups().values() for k, v in gr.items()}
    for name in sorted(R)[a::m]:
        p = H / f"results/cage_all/{name}.npz"
        if p.exists(): continue
        t0 = time.time(); g = Race(R[name]); ref, _, k = spe(g); assert k is not None
        V = cage(g, ref, dirs(g.n)); V = np.vstack([V, np.r_[np.full(g.n, (g.n + 1) / 2), np.nan]]); f = size(V, g.n); np.savez(p, V=V, n=g.n, frac=f); print(name, f"{time.time()-t0:.0f}s", round(f, 3), flush=True); del g; torch.cuda.empty_cache()
