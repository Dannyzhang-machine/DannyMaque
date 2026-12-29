"""核对：与 v17 的精确结果逐桌比较；密集版与普通版一致；圆点与三角都在立体内，且三角在最高处。"""
from pathlib import Path; import numpy as np
H = Path(__file__).resolve().parent; O = H.parents[2] / 'explanation/v17_nonlinear/results'; old = dict(passive='deal2_q', seen='any_p'); rk = lambda x: 2.5 - 1.5 * x
for d in ('boxes', 'fine'):
    for f in sorted((H / d).glob('*.npz')):
        z = np.load(f); k, p = f.stem.split('_'); g = z['dot_all'][:, 0] - z['best_all']; X = z['body']; W = z['W'] / np.linalg.norm(z['W'], axis=1, keepdims=True); sup = (W @ X.T).max(1); out = max((W @ z['dot'] - sup).max(), (W @ z['tri'] - sup).max()); msg = ''
        o = O / ('base.npz' if p == '0' else f"{old.get(k, 'none')}{p}.npz")
        if k in old and o.exists(): msg = f"旧结果逐桌最多差 {abs(rk(np.load(o)['best']) - z['best_all']).max():.1e}"
        if d == 'fine' and (H / 'boxes' / f.name).exists(): b = np.load(H / 'boxes' / f.name); msg += f" 与普通版圆点差 {abs(b['dot_all'] - z['dot_all']).max():.1e}"
        print(f"{d} {f.stem:13s} 平均 {g.mean():.4f} 本桌 {z['dot'][0] - z['tri'][0]:.4f} 最大 {g.max():.4f} 总和误差 {abs(X.sum(1) - 10).max():.0e} 点超出立体 {out:.4f} 三角比最高点低 {z['tri'][0] - X[:, 0].min():.4f} 未均衡 {z['ex'].max():.4f} {msg}")
