"""麻将里专门害一家要自己付多少，只用已有的 signal_v2（七个模型、160,409 个难分局面、五种对手、32 副共用牌山，四家名次都存了）。
害某家 = 让这一家比另外两家多掉多少名。用 16 副牌山按“自己的名次 + λ × 害这一家”挑动作，用另外 16 副算账，再对调，减去 λ=0 时挑的动作。
λ=1 就是为了让他多掉一名，愿意自己掉一名。python price.py"""
import json, sys; import numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
H = Path(__file__).resolve().parent; D = H.parent / 'runs/signal_v2'; M = ['L-3', 'L-2', 'L-1', 'L0', 'L+1', 'L+2', 'L+3']; LAM = np.array([0, .1, .25, .5, 1, 2, 4, 1e6])
def one(p):
    f = dict(np.load(p)); r = f['rank'].astype('d'); s = f['meta'][:, 1]; n = len(r); r = np.stack([r[i][..., (x + np.arange(4)) % 4] for i, x in enumerate(s)]); c = np.zeros(r.shape[:2], bool)      # 自己、下家、对家、上家
    for i, m in enumerate(f['mask']): x = np.flatnonzero(m); c[i, :len(x)] = f['cand'][i, x] & ~f['explore'][i, x]
    u = ~f['audit'].astype(bool) & (c.sum(1) > 1); r, c, w = r[u], c[u], f['weight'][u]; r = np.where(c[..., None, None, None], r, 0); own = -r[..., 0]; o = r[..., 1:]; side = 1.5 * (o - o.mean(-1, keepdims=True)); I = np.arange(len(r)); out = []
    for t in list(range(5)) + [slice(None)]:                                       # 五种对手分开，再合起来（选的时候用五种的平均，噪声小）
        S = 0
        for A, B in ((slice(0, 16), slice(16, 32)), (slice(16, 32), slice(0, 16))):
            g = lambda x, h: x[:, :, t][..., h].mean(-1) if not isinstance(t, slice) else x[:, :, :, h].mean((2, 3)); q = lambda x, h: (x[:, :, t, h].mean(2) if not isinstance(t, slice) else x[:, :, :, h].mean((2, 3))); oa, ob, sa, sb = g(own, A), g(own, B), q(side, A), q(side, B); z0 = np.where(c, oa, -9e9).argmax(1); res = []
            for l in LAM: a = np.where(c[..., None], (oa[..., None] if l < 1e5 else 0) + min(l, 1) * sa / (1 if l < 1 else 1) if l <= 1 else (oa[..., None] / l if l < 1e5 else 0) + sa, -9e9).argmax(1); res.append([(w[:, None] * (ob[I, z0][:, None] - ob[I[:, None], a])).sum() / 3, (w[:, None] * (sb[I[:, None], a, np.arange(3)] - sb[I, z0])).sum() / 3, (w[:, None] * (a != z0[:, None])).sum() / 3])
            S = S + np.array(res) / 2
        out.append(S)
    return M.index(p.parent.name), int(p.stem), np.stack(out), w.sum(), len(w)
if __name__ == '__main__':
    ps = [p for m in M for p in sorted(D.glob(f'{m}/[0-9]*.npz'))]; ps = ps[::int(sys.argv[1])] if len(sys.argv) > 1 else ps; R = list(ProcessPoolExecutor(10).map(one, ps, chunksize=8)); B = 1 + max(x[1] for x in R); T = np.zeros((B, 6, len(LAM), 3)); W = np.zeros(B)
    for m, b, x, w, _ in R: T[b] += x; W[b] += w
    print('局面', sum(x[4] for x in R)); rng = np.random.default_rng(0); k = rng.multinomial(B, [1 / B] * B, 1000).astype(float); X = T.sum(0) / W.sum(); bs = np.einsum('kb,btlz->ktlz', k, T) / (k @ W)[:, None, None, None]
    np.savez(H / 'price.npz', lam=LAM, x=X, boot=bs)
    for t, nm in enumerate(('冒险', '普通', '求稳', '副露', '门清', '五种合起来')):
        print(nm); [print(f'  λ={l:<9g} 自己付 {X[t, i, 0] * 1e3:6.2f}±{bs[:, t, i, 0].std() * 1e3:.2f}  害到 {X[t, i, 1] * 1e3:6.2f}±{bs[:, t, i, 1].std() * 1e3:.2f}（千分之一名） 换动作 {X[t, i, 2]:.0%}  每害 1 名自己付 {X[t, i, 0] / max(X[t, i, 1], 1e-9):.2f} [{np.quantile(bs[:, t, i, 0] / bs[:, t, i, 1], .025):.2f}, {np.quantile(bs[:, t, i, 0] / bs[:, t, i, 1], .975):.2f}]') for i, l in enumerate(LAM) if i]
