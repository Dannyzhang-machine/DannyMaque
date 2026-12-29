"""Facing a riichi, when does each policy leave its best attacking tile?  python maps.py   (exploratory, test walls of probe/)"""
import numpy as np
from residual import data, linear
from ladder import COL, CTX, BASE
from forms import DST
d = data('probe'); c = {k: d['ctx'][:, j] for j, k in enumerate(CTX)}; k = np.flatnonzero(c['riichi'] > 0); g = d['legal'][k]; i = np.arange(len(k))
ev, risk = [np.where(g, d['x'][k][:, :, COL[n]], w) * 1000 for n, w in (('ev', 0), ('risk1', 9))]
b = np.where(g, ev - 1e-3 * risk, -np.inf).argmax(1); tile = BASE[d['tile'][k]]; P = {'rule': linear(d, 'reading')[k].argmax(1)}
for f in ('sum', 'curves', 'pairs', 'tile', 'table'): P[f] = (np.load(DST / 'sum_1.npy') if f == 'sum' else sum(np.load(DST / f'{f}_{s}.npy') for s in range(3)))[k].argmax(1)
P['M-Deep'] = d['y'][k]; value, danger = ev[i, b], risk[i, b] - risk.min(1); ok = value > 0
out = dict(value=value, danger=danger, turn=c['turn'][k] + 1, shanten=c['shanten'][k], ok=ok, block=d['block'][k])
for n, p in P.items(): out['q_' + n] = tile[i, p] != tile[i, b]
np.savez_compressed(DST / 'maps.npz', **out)
if __name__ == '__main__':
    print(len(k), 'with attack value', ok.sum(), 'value', np.percentile(value[ok], [5, 25, 50, 75, 95]).round(), 'danger', np.percentile(danger[ok], [5, 25, 50, 75, 95]).round())
    VE, DE = [0, 250, 500, 1000, 2000, 4000, 1e9], [0, 50, 200, 400, 700, 1100, 1e9]
    for n in P:
        print(n, 'leaves %.3f' % out['q_' + n][ok].mean(), 'same decision as M-Deep %.3f' % (out['q_' + n] == out['q_M-Deep'])[ok].mean())
        for a in range(6): print('   value', VE[a], [round(100 * out['q_' + n][m].mean()) if (m := ok & (value >= VE[a]) & (value < VE[a + 1]) & (danger >= DE[j]) & (danger < DE[j + 1])).sum() > 60 else -1 for j in range(6)])
