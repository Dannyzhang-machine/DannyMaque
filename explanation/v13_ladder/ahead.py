"""Exploratory: does the black box pay now for safety later?  python ahead.py GPU
plan_k = cheapest total deal-in loss of the next k discards if this tile goes first and nothing useful is drawn.
Once a tile has passed, further copies of it are counted as free."""
import sys
import numpy as np
import torch
from ladder import BASE, COL, OUT, RULES, columns, fit_one
from residual import data, situations

dev = f'cuda:{sys.argv[1]}'
torch.set_num_threads(2)
d = data('probe')
fs = sorted((OUT / 'probe').glob('*.npz'))
hand = np.concatenate([np.load(p)['hand'] for p in fs]).astype(int)
c = np.load(OUT / 'consensus.npz')
S, n = situations(d), len(hand)
fb = d['ctx'][:, 6] > 0
print('share of choices where the attack value is zero for every tile')
for k in ('all', 'quiet 3+ away t1-6', 'quiet 2 away t1-6', 'quiet 1 away t1-6', 'riichi 3+ away', 'riichi 2 away'):
    print('  %-20s %.3f' % (k, fb[S[k]].mean()))
base = BASE[d['tile']].astype(int)
r = d['x'][:, :, COL['risk1']].astype('f') * 1000
kind = np.full((n, 34), np.inf, 'f')
for j in range(14):
    w = np.flatnonzero(d['legal'][:, j]); kind[w, base[w, j]] = np.minimum(kind[w, base[w, j]], r[w, j])
K = 6
def plan(rows, first):
    """dp[j] cheapest loss to cover j further discards with other kinds"""
    dp = np.full((len(rows), K), np.inf, 'f'); dp[:, 0] = 0
    for t in range(34):
        cost = np.where(first == t, np.inf, kind[rows, t]); has = np.isfinite(cost) & (hand[rows, t] > 0)
        if not has.any(): continue
        a, h = np.flatnonzero(has), hand[rows, t][has]
        old, new = dp[a], dp[a].copy()
        for j in range(1, K):
            new[:, j] = np.minimum(new[:, j], old[np.arange(len(a)), np.maximum(j - h, 0)] + cost[a])
        dp[a] = new
    need = lambda k: np.maximum(k - hand[rows, first], 0)
    own = kind[rows, first]
    return np.stack([own + np.minimum(dp[np.arange(len(rows)), need(k)], 1e5) for k in (1, 3, 5)], 1)
rii = d['ctx'][:, 4] > 0
P = np.zeros((n, 14, 3), 'f')
for j in range(14):
    w = np.flatnonzero(d['legal'][:, j] & rii); P[w, j] = plan(w, base[w, j])
i = np.arange(n)
diff = base[i, c['rule']] != BASE[d['act']]
print('\nriichi, black minus rule where they differ: loss now | next 3 | next 5 discards (points)')
for tag, extra in (('all differing', diff), ('six models agree', diff & (c['votes'] == 5))):
    for s in ('riichi tenpai', 'riichi 1 away', 'riichi 2 away', 'riichi 3+ away'):
        w = extra & S[s]; g = P[i, d['y']][w] - P[i, c['rule']][w]
        se = g.std(0) / np.sqrt(len(g))
        pay = (g[:, 0] > 20) & (g[:, 1] < -20)
        print('  %-17s %-15s n %5d  %+6.0f | %+6.0f | %+6.0f   se %s  pays now, saves later %.3f reverse %.3f' % (tag, s, w.sum(), *g.mean(0), se.round(0), pay.mean(), ((g[:, 0] < -20) & (g[:, 1] > 20)).mean()))
print('\nriichi agreement on held-out walls, full rule refitted on riichi choices, with and without plan terms')
cols = columns(RULES['reading+both'])
sh = d['ctx'][:, 1]
ext = [P[:, :, 1] / 1000, P[:, :, 2] / 1000]
ext += [e * (sh >= 2)[:, None] for e in ext]
X = np.concatenate([d['x'][:, :, cols], np.stack(ext, 2)], 2)
tr, va = rii & (d['block'] < 18), rii & (d['block'] >= 18)
ok = {}
for tag, use in (('without', len(cols)), ('with', X.shape[2])):
    q = [k for k in range(use) if X[tr][:, :, k][d['legal'][tr]].std() > 0]
    w, g = fit_one(X[tr], d['legal'][tr], d['y'][tr], q, dev)
    s = np.where(d['legal'], X[:, :, q].astype('d') @ w, -np.inf)
    ok[tag] = base[i, s.argmax(1)] == BASE[d['act']]
    print('  %-8s' % tag, 'all %.4f' % ok[tag][va].mean(), ' '.join('%s %.4f' % (k, ok[tag][va & S[k]].mean()) for k in ('riichi tenpai', 'riichi 1 away', 'riichi 2 away', 'riichi 3+ away')), 'grad %.0e' % g)
per = np.array([[ok['with'][va & (d['block'] == b)].mean() - ok['without'][va & (d['block'] == b)].mean()] for b in range(18, 24)]).ravel()
print('  gain by held-out block', per.round(4))
