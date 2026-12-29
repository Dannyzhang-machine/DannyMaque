"""事后复查：去掉部分 x、去掉同线配对、牌山分两半。用法同 share.py。"""
exec(open('explanation/v18_predict/share.py', encoding='utf-8').read().split('rng = ')[0])
same = (line[:, None] == line[None]) & (line != '')[:, None]
def run(keep, w):
    c = np.bincount(I.ravel(), np.repeat(w, 12), n * n); B = (np.bincount(I.ravel(), (Y * w[:, None]).ravel(), n * n) / np.maximum(c, 1)).reshape(n, n)
    f = -np.array([B[r][off[r]].mean() for r in range(n)]) * 38 / 39; s = []
    for r in range(n): o = off[r] & keep[r]; x = f[o] - f[o].mean(); s.append((x @ B[r][o]) / (x @ x) / (35 / 37))
    s = np.array(s); return np.array([s[g].mean() for g in G.values()] + [s[G['激进']].mean() - s[G['保守']].mean()])
rng = np.random.default_rng(1); A = np.ones((n, n), bool); h = np.arange(W) % 2 == 0
print('激进 保守 其余 激进减保守 [差的 95% 区间]')
for nm, k, w0 in (('全部', A, 1.), ('前半牌山', A, h * 1.), ('后半牌山', A, ~h * 1.), ('去掉同一条线', ~same, 1.), ('x 不含 L+3', A & (line != 'L+3')[None], 1.), ('x 只取其余 15 个', A & G['其余'][None], 1.)):
    w0 = w0 * np.ones(W); b = np.array([run(k, w0 * np.bincount(rng.integers(0, W, W), minlength=W))[3] for _ in range(100)]); print(nm, np.round(run(k, w0), 3), np.round(np.percentile(b, [2.5, 97.5]), 3), flush=True)
