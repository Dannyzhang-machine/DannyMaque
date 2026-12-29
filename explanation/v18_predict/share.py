"""x 每强 1 名，同桌的 r 承担几分之几。份额 = 斜率 / (35/37)，因为换掉 x 时其余两家的平均也会轻微改变。"""
import sys, numpy as np; sys.path.insert(0, 'explanation/v14_elo/analysis')
from base import q, mr, n, W, N, L
st = np.load('explanation/v14_elo/analysis/style.npz'); deal = st['deal']
line = np.array([x.rsplit('_', 1)[0] if x.rsplit('_', 1)[0] in L else '' for x in N])
G = {'激进': np.isin(line, ['L-3', 'L-2', 'L-1']), '保守': np.isin(line, ['L+1', 'L+2', 'L+3'])}; G['其余'] = ~(G['激进'] | G['保守'])
pr = [(a, b) for a in range(4) for b in range(4) if a != b]; I = np.stack([q[:, a] * n + q[:, b] for a, b in pr], 1); Y = np.stack([mr[:, a] for a, _ in pr], 1)
off = ~np.eye(n, dtype=bool)
def fit(w):
    c = np.bincount(I.ravel(), np.repeat(w, 12), n * n); B = (np.bincount(I.ravel(), (Y * w[:, None]).ravel(), n * n) / np.maximum(c, 1)).reshape(n, n)
    f = -np.array([(B[r][off[r]]).mean() for r in range(n)]) * 38 / 39; f = f - f.mean(); s = np.empty(n); R = np.zeros((n, n))
    for r in range(n):
        o = off[r]; x = f[o] - f[o].mean(); y = B[r][o] - B[r][o].mean(); s[r] = (x @ y) / (x @ x) / (35 / 37); R[r, o] = y - x / 3 * 35 / 37
    out = [s[g].mean() for g in G.values()]
    out += [out[0] - out[1], np.polyfit(deal, s, 1)[0] * np.ptp(deal), np.polyfit(f, s, 1)[0] * np.ptp(f)]
    out += [R[np.ix_(G[a], G[b])].sum() / off[np.ix_(G[a], G[b])].sum() for a in G for b in G]
    return np.array(out), s
rng = np.random.default_rng(0); p, s = fit(np.ones(W)); bs = np.array([fit(np.bincount(rng.integers(0, W, W), minlength=W).astype(float))[0] for _ in range(int(sys.argv[1]))])
lo, hi = np.percentile(bs, [2.5, 97.5], 0); nm = [f'份额 {a}' for a in G] + ['激进减保守', '放铳率全程变化', '自身实力全程变化'] + [f'多亏(名) r={a} x={b}' for a in G for b in G]
for a, b, c, d, e in zip(nm, p, lo, hi, bs.std(0)): print(f'{a:22s} {b:+.4f} [{c:+.4f}, {d:+.4f}] 误差 {e:.4f}')
print('全部平均', s.mean()); print('检验 1/3 的规则:', ['落空' if (l > 1/3 or h < 1/3) and abs(v - 1/3) > .033 else '没有落空' if l > 1/3 - .033 and h < 1/3 + .033 else '分不清' for v, l, h in zip(p[:3], lo[:3], hi[:3])])
