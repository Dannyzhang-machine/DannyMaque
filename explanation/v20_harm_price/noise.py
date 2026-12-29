"""麻将 λ→∞（只求害一家）时，挑动作用的牌山从 4 副加到 16 副，自己付的和害到的怎么变。算账始终用另外 16 副。"""
import sys, numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
import price as Q
def one(p):
    f = dict(np.load(p)); r = f['rank'].astype('d'); s = f['meta'][:, 1]; r = np.stack([r[i][..., (x + np.arange(4)) % 4] for i, x in enumerate(s)]); C = []
    for ex in (0, 1):
        c = np.zeros(r.shape[:2], bool)
        for i, m in enumerate(f['mask']): x = np.flatnonzero(m); c[i, :len(x)] = f['cand'][i, x] & (~f['explore'][i, x] | bool(ex))
        C.append(c)
    out = []; I = np.arange(len(r)); w0 = f['weight'] * ~f['audit'].astype(bool); own = -r[..., 0]; o = r[..., 1:]; side = 1.5 * (o - o.mean(-1, keepdims=True))
    for c in C:
        w = w0 * (C[0].sum(1) > 1)
        for k in (4, 8, 16):
            S = 0
            for A, B in ((slice(0, k), slice(16, 32)), (slice(16, 16 + k), slice(0, 16))): oa, ob, sa, sb = (np.where(c.reshape(*c.shape, *[1] * (x.ndim - 4)), x[:, :, :, h].mean((2, 3)), 0) for x, h in ((own, A), (own, B), (side, A), (side, B))); z = np.where(c, oa, -9e9).argmax(1); a = np.where(c[..., None], sa, -9e9).argmax(1); S = S + np.array([(w[:, None] * (ob[I, z][:, None] - ob[I[:, None], a])).sum(), (w[:, None] * (sb[I[:, None], a, np.arange(3)] - sb[I, z])).sum()]) / 6
            out.append(S)
    return np.array(out), w0.sum()
if __name__ == '__main__':
    R = list(ProcessPoolExecutor(6).map(one, sorted(Q.D.glob('L*/[0-9]*.npz')), chunksize=8)); X = sum(x[0] for x in R) / sum(x[1] for x in R)
    for i, x in enumerate(X): print(('主要动作', '加上额外探索的动作')[i // 3], (4, 8, 16)[i % 3], '副挑', f'自己付 {x[0]*1e3:.2f} 害到 {x[1]*1e3:.2f} 价格 {x[0]/x[1]:.2f}')
