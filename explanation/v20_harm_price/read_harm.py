"""重测的读数。每个局面全部合法动作 × 全部牌山，四家名次。牌山分 8 份轮流，用 7 份挑、1 份算账；另报挑动作用较少牌山时的结果。区间按块重抽。
python read_harm.py 目录 [局面条件]。价格 = 只求害某一家时自己多掉的名次 ÷ 害到的名次。"""
import sys; from pathlib import Path; import numpy as np
def ks(K): return tuple(k for k in (8, 16, 32, 64, 128, 256) if k < K * 7 // 8) + (K * 7 // 8,)
def one(p):
    f = dict(np.load(p)); r = f['rank'][:, :, 0].astype('d'); KS = ks(r.shape[2]); s = f['meta'][:, 1]; w = f['weight']; c = np.isfinite(r[..., 0, 0]); r = np.where(c[..., None, None], r, 0); r = np.stack([r[i][..., (x + np.arange(4)) % 4] for i, x in enumerate(s)]); u = c.sum(1) > 1; r, c, w = r[u], c[u], w[u]
    own = -r[..., 0]; o = r[..., 1:]; side = 1.5 * (o - o.mean(-1, keepdims=True)); K = r.shape[2]; b = K // 8; I = np.arange(len(r)); out = np.zeros((len(KS), 2)); per = []
    for h in range(8):
        T = np.arange(h * b, h * b + b); S = np.concatenate([np.arange((h * b + b + z) % K, (h * b + b + z) % K + 1) for z in range(K - b)]); ob, sb = own[:, :, T].mean(2), side[:, :, T].mean(2)
        for i, k in enumerate(KS): oa, sa = own[:, :, S[:k]].mean(2), side[:, :, S[:k]].mean(2); z = np.where(c, oa, -9e9).argmax(1); a = np.where(c[..., None], sa, -9e9).argmax(1); x = np.stack([ob[I, z][:, None] - ob[I[:, None], a], sb[I[:, None], a, np.arange(3)] - sb[I, z]], -1).mean(1); out[i] += (w[:, None] * x).sum(0) / 8
    return out, w.sum(), len(w), c.sum()
if __name__ == '__main__':
    R = [one(p) for p in sorted(Path(sys.argv[1]).glob('[0-9]*.npz'))]; X = np.stack([x[0] for x in R]); n = len(R); k = np.random.default_rng(0).multinomial(n, [1 / n] * n, 2000); m = X.sum(0) / sum(x[1] for x in R) * 1e3; bs = np.einsum('kb,bij->kij', k, X); print('块', n, '局面', sum(x[2] for x in R), '平均动作数', round(sum(x[3] for x in R) / sum(x[2] for x in R), 1))
    KS = ks(np.load(sorted(Path(sys.argv[1]).glob('[0-9]*.npz'))[0])['rank'].shape[3]); print(KS)
    for i, q in enumerate(KS): p = bs[:, i, 0] / bs[:, i, 1]; print(f'{q:4d} 副挑  自己付 {m[i, 0]:.2f}  害到 {m[i, 1]:.2f}（千分之一名） 价格 {m[i, 0] / m[i, 1]:.2f} [{np.quantile(p, .025):.2f}, {np.quantile(p, .975):.2f}]')
