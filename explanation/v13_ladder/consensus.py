"""Which disagreements matter? Peers as the yardstick, the black box's own scores as the price.

    python consensus.py GPU     # needs probe/, record/ and fit.json
"""
import sys
import numpy as np
import torch
from ladder import BASE, COL, CTX, OUT, load_rows, save
from residual import data, linear, mlp, situations

dev = f'cuda:{sys.argv[1]}'
files = sorted((OUT / 'probe').glob('*.npz'))
d = data('probe')
q = np.concatenate([np.load(p)['q'] for p in files])
peers = np.concatenate([np.load(p)['peers'] for p in files])
names = list(np.load(files[0])['names'])
n, i = len(d['y']), np.arange(len(d['y']))
q = np.where(d['legal'], q, -np.inf)
print('choices', n, 'black plays its top score', (q.argmax(1) == d['y']).mean().round(4))

rec = data('record')
both = {k: np.concatenate([rec[k], d[k]]) for k in ('x', 'legal', 'tile', 'act', 'ctx', 'y')}
train = np.arange(len(both['y'])) < len(rec['y'])
free = np.mean([torch.log_softmax(torch.as_tensor(mlp(both, train, dev, s)), 1).numpy()[~train] for s in range(3)], 0)
slot = lambda t: (d['tile'] == t[:, None]).argmax(1)
pick = {r: linear(d, r).argmax(1) for r in ('attack', 'basic', 'reading', 'reading+price', 'reading+craft', 'reading+both')}
pick['same facts, free'] = free.argmax(1)
pick |= {k: slot(peers[:, j]) for j, k in enumerate(names)}
base = {k: BASE[d['tile'][i, v]] for k, v in pick.items()}
b = BASE[d['act']]
best = q[i, d['y']]
sd = np.nanstd(np.where(np.isfinite(q), q, np.nan), 1)
cost = {k: best - q[i, v] for k, v in pick.items()}
print('\nagreement with black, mean loss on its own scale, loss share of random legal pick')
rnd = best - np.nanmean(np.where(np.isfinite(q), q, np.nan), 1)
for k in pick:
    same = base[k] == b
    print(f'{k:18s} agree {same.mean():.4f}  loss {np.where(same, 0, cost[k]).mean():.4f}  per differing choice {cost[k][~same].mean():.4f}')
print('random pick loss', rnd.mean().round(4))
P = np.stack([base[k] for k in names], 1)
print('\npeer pairs', {f'{names[a]}/{names[c]}': round(float((P[:, a] == P[:, c]).mean()), 3) for a in range(5) for c in range(a)})
votes = (P == b[:, None]).sum(1)
print('\nblack by number of peers who agree with it: share, full rule agrees, free agrees')
for v in range(6):
    w = votes == v
    print(v, round(w.mean(), 4), round((base['reading+both'] == b)[w].mean(), 4), round((base['same facts, free'] == b)[w].mean(), 4),
          'loss of rule', round(np.where(base['reading+both'] == b, 0, cost['reading+both'])[w].sum() / np.where(base['reading+both'] == b, 0, cost['reading+both']).sum(), 3))
print('\nby situation: share of choices | agree rule, free, S42 | loss per choice rule, free, S42 | share of rule loss')
L = {k: np.where(base[k] == b, 0, cost[k]) for k in pick}
for s, w in situations(d).items():
    if w.sum() < 300: continue
    print('%-20s %.3f | %.3f %.3f %.3f | %.4f %.4f %.4f | %.3f' % (s, w.mean(), *[(base[k] == b)[w].mean() for k in ('reading+both', 'same facts, free', 'S42')],
          *[L[k][w].mean() for k in ('reading+both', 'same facts, free', 'S42')], L['reading+both'][w].sum() / L['reading+both'].sum()))
con = (votes == 5) & (base['reading+both'] != b)
print('\nall six strong models agree, rule differs:', con.mean().round(4), 'free also differs', ((base['same facts, free'] != b) & con).mean().round(4))
r, y = pick['reading+both'], d['y']
g = lambda k: d['x'][i, y, COL[k]] - d['x'][i, r, COL[k]]
for s, w in situations(d).items():
    w = w & con
    if w.sum() < 200: continue
    k, rk = g('keep')[w], g('risk1')[w] * 1000
    print('%-20s n %5d risk %+7.0f ev %+7.0f win%% %+5.1f outs %+5.2f | safer %.2f riskier %.2f | back %.2f keeps %.2f | loss %.3f' % (s, w.sum(), rk.mean(),
          g('ev')[w].mean() * 1000, g('win')[w].mean() * 100, g('outs')[w].mean(), (rk < -20).mean(), (rk > 20).mean(), (k < 0).mean(), (k > 0).mean(), L['reading+both'][w].mean()))
np.savez(OUT / 'consensus.npz', votes=votes.astype(np.int8), free=pick['same facts, free'].astype(np.int8), rule=r.astype(np.int8), loss=L['reading+both'])
