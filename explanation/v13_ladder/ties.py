"""Exploratory: several discards are equal for the attack. Which one goes first, the dangerous or the safe one?
    python ties.py test LO HI | probe | show
Tie set: tile kinds within 10 points and 0.1% win rate of the best attack value; no value honours, dora or red fives;
black's tile is in the set and danger inside the set spans at least 20 points."""
import sys
import numpy as np
from ladder import BASE, COL, OUT, read

def ties(p):
    z = np.load(p); x, lg, tile = z['x'], z['legal'], BASE[z['tile']].astype(int)
    c = lambda k: x[:, :, COL[k]]
    ev, win, risk = c('ev') * 1000, c('win') * 100, c('risk1') * 1000
    first = np.stack([(tile[:, :j] == tile[:, j:j + 1]).any(1) for j in range(14)], 1)
    sp = sum(c(f'{k}_{s}') for k in ('yakuhai', 'dora', 'aka') for s in ('early', 'later')) > 0
    m = np.where(lg, ev, -1).max(1, keepdims=True); mw = np.where(lg, win, -1).max(1, keepdims=True)
    T = lg & ~sp & ~first & (ev >= m - 10) & (win >= mw - .1) & (m > 0)
    k = T.sum(1)
    hi, lo = np.where(T, risk, -np.inf).max(1), np.where(T, risk, np.inf).min(1)
    ok = (k >= 2) & (hi - lo >= 20)
    ctx = z['ctx']
    picks = [('black', BASE[z['act']].astype(int))]
    if 'peers' in z: picks += [(str(n), BASE[z['peers'][:, j]].astype(int)) for j, n in enumerate(z['names'])]
    out = []
    for n, t in picks:
        h = (tile == t[:, None]) & T; w = ok & h.any(1); a = h[w].argmax(1); r = risk[w, a]
        honor_safe = None
        out.append((n, np.column_stack([ctx[w][:, [0, 1, 4, 5]], k[w], r >= hi[w] - 1, r <= lo[w] + 1, (r - lo[w]) / (hi[w] - lo[w]),
                    ((np.where(T, risk, 0).sum(1)[w] / k[w]) - lo[w]) / (hi[w] - lo[w]), np.full(w.sum(), int(p.stem))]).astype('f')))
    return out

if __name__ == '__main__':
    kind = sys.argv[1]
    if kind == 'test':
        lo, hi = map(int, sys.argv[2:])
        np.save(OUT / f'ties_{lo:02d}.npy', np.concatenate([ties(OUT / 'test' / f'{b:04d}.npz')[0][1] for b in range(lo, hi)]))
    elif kind == 'probe':
        res = {}
        for p in sorted((OUT / 'probe').glob('*.npz')):
            for n, a in ties(p): res.setdefault(n, []).append(a)
        for n, a in res.items():
            a = np.concatenate(a); q = (a[:, 2] == 0) & (a[:, 3] == 0)
            print('%-8s quiet t7+: most dangerous %.3f safest %.3f | riichi: %.3f %.3f' % (n, *[a[w][:, c].mean() for w in (q & (a[:, 0] > 6), a[:, 2] > 0) for c in (5, 6)]))
    else:
        a = np.concatenate([np.load(p) for p in sorted(OUT.glob('ties_*.npy'))])
        q = (a[:, 2] == 0) & (a[:, 3] == 0); rng = np.random.default_rng(0)
        def line(tag, w):
            v = a[w]; b = v[:, 9].astype(int); B = np.zeros((96, 5)); N = np.bincount(b, minlength=96)
            for j, col in enumerate((5, 6, 7, 8)): B[:, j] = np.bincount(b, v[:, col], 96)
            s = rng.integers(0, 96, (3000, 96)); ci = np.percentile(B[s, 0].sum(1) / N[s].sum(1), [2.5, 97.5])
            print('%-26s n %6d tiles %.2f chance %.2f | throws most dangerous %.3f [%.3f %.3f] safest %.3f | position %.2f random %.2f' % (tag, len(v), v[:, 4].mean(), (1 / v[:, 4]).mean(), v[:, 5].mean(), *ci, v[:, 6].mean(), v[:, 7].mean(), v[:, 8].mean()))
        for lo, hi in ((0, 3), (3, 6), (6, 9), (9, 12), (12, 19)): line(f'quiet turn {lo + 1}-{hi}', q & (a[:, 0] > (lo if lo else -1)) & (a[:, 0] <= hi))
        for s in (0, 1, 2, 3): line(f'quiet {s} away, turn 7+', q & (a[:, 0] > 6) & (a[:, 1] == s))
        line('quiet turn 7+, two tiles', q & (a[:, 0] > 6) & (a[:, 4] == 2))
        line('two calls', (a[:, 2] == 0) & (a[:, 3] > 0))
        for s in (0, 1, 2, 3): line(f'riichi {s} away', (a[:, 2] > 0) & (a[:, 1] == s))
        line('riichi, two tiles', (a[:, 2] > 0) & (a[:, 4] == 2))
        line('riichi all', a[:, 2] > 0)
