"""误差来自牌山还是局面：同样的局面只用一部分牌山，看价格区间宽度变不变。"""
import sys; from pathlib import Path; import numpy as np, read_harm as H
f0 = np.load
for K in (32, 64, 128, 512):
    H.np.load = lambda p, K=K: (lambda f: {**f, 'rank': f['rank'][:, :, :, :K]})(dict(f0(p))); R = [H.one(p) for p in sorted(Path(sys.argv[1]).glob('[0-9]*.npz'))]; X = np.stack([x[0][-1] for x in R]); n = len(R); k = np.random.default_rng(0).multinomial(n, [1 / n] * n, 2000); b = k @ X; q = np.quantile(b[:, 0] / b[:, 1], [.025, .975]); print(K, '副 价格', round(X[:, 0].sum() / X[:, 1].sum(), 2), q.round(2))
