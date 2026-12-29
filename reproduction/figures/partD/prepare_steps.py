"""b 的数据。用五种对手的前 8 副牌山平均量出每个动作比本局面平均好多少，按大小分三档，看它在另外 16 副牌山上、分别面对五种对手时值多少。→ steps.npz"""
import numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
D = Path(__file__).resolve().parents[3] / "explanation/runs/signal_v2"; M = ["L-3", "L-2", "L-1", "L0", "L+1", "L+2", "L+3"]; ED = [.03, .06, .12, .24]
def one(p):
    f = dict(np.load(p)); r, s = f["rank"], f["meta"][:, 1]; q = -np.stack([r[i][..., x] for i, x in enumerate(s)]).astype("d"); c = np.zeros(q.shape[:2], bool)
    for i, m in enumerate(f["mask"]): x = np.flatnonzero(m); c[i, :len(x)] = f["cand"][i, x] & ~f["explore"][i, x]
    u = ~f["audit"].astype(bool) & (c.sum(1) > 1); q, c, w = q[u], c[u], f["weight"][u]; q = np.where(c[..., None, None], q, 0); n = c.sum(1); q -= q.sum(1, keepdims=True) / n[:, None, None, None]; a, b = q[..., :8].mean((-1, -2))[c], q[..., 16:].mean(-1)[c]; ww = np.repeat((w / n)[:, None], c.shape[1], 1)[c]; k = np.digitize(abs(a), ED) - 1; g = np.sign(a)[:, None] * b; T = np.zeros((3, 7))
    for j in range(3): t = k == j; T[j] = [ww[t].sum(), *(ww[t, None] * g[t]).sum(0), t.sum()]
    return M.index(p.parent.name), int(p.stem), T
if __name__ == "__main__":
    ps = [p for m in M for p in sorted(D.glob(f"**/{m}/[0-9]*.npz"))]; R = list(ProcessPoolExecutor(8).map(one, ps, chunksize=16)); Q = np.zeros((7, 1 + max(r[1] for r in R), 3, 7))
    for m, b, x in R: Q[m, b] += x
    T = Q.sum(0); g = lambda t: t[..., 1:6] / t[..., :1]; rng = np.random.default_rng(0); n = len(T); W = rng.multinomial(n, [1 / n] * n, size=1000); B = g(np.einsum("sb,bkj->skj", W, T)); BM = g(np.einsum("sb,mbkj->smkj", W, Q)); m = g(T.sum(0)); mm = g(Q.sum(1))
    np.savez(Path(__file__).parent / "steps.npz", mean=m, lo=np.percentile(B, 2.5, 0), hi=np.percentile(B, 97.5, 0), n=T.sum(0)[:, 6], model=mm, model_se=BM.std(0)); np.set_printoptions(precision=4, suppress=True, linewidth=150); print(m)
    for k in range(3): d = BM[:, :, k] - BM[:, :, k].mean(-1, keepdims=True); e = mm[:, k] - mm[:, k].mean(-1, keepdims=True); print("档", k, "七模型×五对手\n", mm[:, k], "\n误差中位", np.median(BM[:, :, k].std(0)), "偏离本模型平均/误差 最大 %.1f" % (abs(e) / d.std(0)).max(), "超过1.96的个数", int((abs(e) / d.std(0) > 1.96).sum()), "/35")
