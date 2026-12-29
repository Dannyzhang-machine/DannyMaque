"""Where attack value and danger both call it a draw, do strong models still agree?  python tied.py
Draw: black's tile and the rule's tile differ by under D danger points and under E attack points."""
import numpy as np
from ladder import BASE, COL, OUT
from residual import data, linear
d = data('probe'); fs = sorted((OUT / 'probe').glob('*.npz'))
q = np.concatenate([np.load(p)['q'] for p in fs]); P = BASE[np.concatenate([np.load(p)['peers'] for p in fs])]
n = len(q); i = np.arange(n); y = d['y']; B = BASE[d['tile']]; b = B[i, y]
s = linear(d, 'reading'); r = s.argmax(1); rb = B[i, r]
ev, risk = d['x'][:, :, COL['ev']] * 1000, d['x'][:, :, COL['risk1']] * 1000
loss = np.where(b == rb, 0, q[i, y] - q[i, r])
diff = b != rb
de, dr = ev[i, y] - ev[i, r], risk[i, y] - risk[i, r]
threat = (d['ctx'][:, 4] > 0) | (d['ctx'][:, 5] > 0)
print('all loss: quiet %.3f' % (loss[~threat].sum() / loss.sum()))
for E in (10, 30, 100):
    w = diff & (abs(dr) < 20) & (abs(de) < E)
    print('draw within 20 danger, %d attack: share of differing %.3f, of loss %.3f, quiet part of it %.3f, mean loss %.2f vs other differing %.2f' % (E, w.sum() / diff.sum(), loss[w].sum() / loss.sum(), (~threat)[w].mean(), loss[w].mean(), loss[diff & ~w].mean()))
# rule-blind sets: tile kinds the two numbers cannot separate from the rule's own pick
first = np.stack([(B[:, :j] == B[:, j:j + 1]).any(1) for j in range(14)], 1)
for E in (10, 30):
    T = d['legal'] & ~first & (abs(ev - ev[i, r][:, None]) < E) & (abs(risk - risk[i, r][:, None]) < 20)
    k = T.sum(1); inT = lambda t: ((B == t[:, None]) & T).any(1)
    w = (k >= 2) & inT(b)
    allin = w & np.all([inT(P[:, j]) for j in range(5)], 0)
    print('E %d: choices with 2+ such tiles %.3f, black inside %.3f; tiles %.2f' % (E, (k >= 2).mean(), w[k >= 2].mean(), k[w].mean()))
    for tag, u in (('all', w), ('2 tiles', w & (k == 2)), ('3+ tiles', w & (k > 2))):
        chance = (1 / k[u]).mean()
        print('   %-8s n %6d chance %.3f | peers agree with black %s | rule %.3f | all six same %.3f (chance %.4f)' % (tag, u.sum(), chance, ' '.join('%.3f' % (P[u, j] == b[u]).mean() for j in range(5)), (rb == b)[u].mean(), (P[u] == b[u][:, None]).all(1).mean(), (1. / k[u] ** 5).mean()))
