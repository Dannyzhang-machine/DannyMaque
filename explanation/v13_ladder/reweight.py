"""Facing a riichi, is M-Deep only the rule with another weight on risk?  python reweight.py   (exploratory)
Everything is chosen on record/ and scored on the test walls of probe/."""
import json, sys
import numpy as np, torch
torch.set_num_threads(4)
from residual import data, linear, hit
from where import load_nets, score, join
from ladder import COL, CTX, OUT, RULES, columns
P = np.r_[0, np.geomspace(.05, 20, 45)]
R, T = data('record'), data('probe')


def cut(d, k): return {n: d[n][k] for n in ('x', 'ctx', 'legal', 'tile', 'act', 'y', 'block')}
def ctx(d, n): return d['ctx'][:, CTX.index(n)]
def grid(d):                                                    # agreement of every position at every weight
    e = d['x'][:, :, COL['ev']] + 1e-3 * d['x'][:, :, COL['fb_outs']]; r = d['x'][:, :, COL['risk1']]
    return np.stack([hit(d, np.where(d['legal'], e - p * r - 1e-7 * d['tile'], -np.inf)) for p in P], 1)
def logit(d, cols, l2=1e-4):                                     # linear terms refitted on these positions only
    x = torch.as_tensor(d['x'][:, :, cols]); g = torch.as_tensor(d['legal']); y = torch.as_tensor(d['y']); sd = x[g].std(0).clamp_min(1e-6); w = torch.zeros(len(cols), requires_grad=True); o = torch.optim.LBFGS([w], max_iter=60, line_search_fn='strong_wolfe')
    def f(): o.zero_grad(); l = torch.nn.functional.cross_entropy((x / sd @ w).masked_fill(~g, -torch.inf), y) + l2 * (w ** 2).sum(); l.backward(); return l
    o.step(f); return (w / sd).detach().numpy()


out = {}
for s, f in (('riichi', lambda d: ctx(d, 'riichi') > 0), ('quiet', lambda d: (ctx(d, 'riichi') == 0) & (ctx(d, 'open2') == 0))):
    a, b = cut(R, f(R)), cut(T, f(T)); r = out[s] = dict(n=[len(a['y']), len(b['y'])]); ga, gb = grid(a), grid(b)
    r['rule'], r['written'] = [100 * hit(b, linear(b, n)).mean() for n in ('reading', 'reading+both')]; k = ga.mean(0).argmax(); r['own weight'] = 100 * gb[:, k].mean(); r['weight'] = float(P[k]); r['best weight on test'] = 100 * gb.mean(0).max()
    cell = lambda d: np.minimum(ctx(d, 'turn') // 3, 5).astype(int) * 100 + np.minimum(ctx(d, 'shanten'), 4).astype(int) * 10 + ctx(d, 'rank').astype(int); ca, cb = cell(a), cell(b); h = gb[:, k].copy()
    for q in np.unique(cb):
        if (ca == q).sum() >= 200: h[cb == q] = gb[cb == q, ga[ca == q].mean(0).argmax()]
    r['weight by turn, distance, rank'] = 100 * h.mean()
    for n in ('reading', 'reading+both'): c = columns(RULES[n]); r[f'{n}, refitted here'] = 100 * hit(b, np.where(b['legal'], b['x'][:, :, c] @ logit(a, c), -np.inf)).mean()
    net = score(load_nets('cpu'), join(b['x'], b['ctx']), b['legal'], 'cpu'); r['network'] = 100 * hit(b, net).mean()
    i = np.arange(len(b['y'])); rule = linear(b, 'reading').argmax(1); dif = ~hit(b, linear(b, 'reading')); dr = 1000 * (b['x'][i, b['y'], COL['risk1']] - b['x'][i, rule, COL['risk1']])
    for n, m in (('safer', dr <= -20), ('same', abs(dr) < 20), ('riskier', dr >= 20)): m = m & dif; r[f'missed, M-Deep {n}'] = dict(share=100 * m.sum() / dif.sum(), own_weight=100 * gb[m, k].mean(), written=100 * hit(b, linear(b))[m].mean(), network=100 * hit(b, net)[m].mean())
    print(s); [print('  ', n, v if not isinstance(v, dict) else {p: round(float(q), 1) for p, q in v.items()}) for n, v in r.items()]
json.dump(out, open(OUT / 'reweight.json', 'w'), indent=1, default=float)
