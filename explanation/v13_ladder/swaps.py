"""Which swaps carry M-Deep's lead? Uses the finished continuations in fork/ only.  python swaps.py

Exploratory, written after the main results. Unit: points in the hand, M-Deep's tile minus the rule's.
quiet = no opposing riichi and no opponent with two open melds. same danger = predicted losses within 20 points.
"""
import json, os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; RUN = HERE.parent / 'runs/v13_ladder'
T34 = [f'{n}{s}' for s in 'mps' for n in range(1, 10)] + list('ESWNPFC')
T37 = T34 + ['5mr', '5pr', '5sr']; B34 = np.array([*range(34), 4, 13, 22]); ID = {t: i for i, t in enumerate(T37)}
nxt = lambda t: t // 9 * 9 + (t % 9 + 1) % 9 if t < 27 else (27 + (t - 26) % 4 if t < 31 else 31 + (t - 30) % 3)
z = [np.load(p) for p in sorted((RUN / 'fork').glob('[0-9]*.npz'))]; assert len(z) == 96
R, S = [np.concatenate([a[k] for a in z]) for k in ('rows', 'score')]
col = {k: j for j, k in enumerate(z[0]['cols'])}; c = lambda k: R[:, col[k]]
n = len(R); seat = c('seat').astype(int); black, rule = c('black').astype(int), c('rule').astype(int)
kyoku = c('kyoku').astype(int); selfwind, roundwind = 27 + (seat - kyoku % 4) % 4, 27 + kyoku // 4
dora = np.zeros((n, 34), bool); i = 0
for a in z:
    for p in a['prefix']:
        for line in str(p).split('\n'):
            if 'dora_marker' in line:
                dora[i, nxt(B34[ID[json.loads(line)['dora_marker']]])] = True
        i += 1
assert i == n and dora.any(1).all()


def kind(t):
    """bonus tile first, then the tile's own class"""
    b = B34[t]; q = b % 9
    k = np.where(b >= 27, np.where((b >= 31) | (b == selfwind) | (b == roundwind), 'value', 'guest'), np.where((q == 0) | (q == 8), 'terminal', np.where((q == 1) | (q == 7), '28', '3-7')))
    return np.where(dora[np.arange(n), b] | (t >= 34), 'bonus', k)


kb, kr = kind(black), kind(rule)
own = np.take_along_axis(S, seat[:, None, None, None, None], 4)[..., 0] - R[np.arange(n), [col[f's{s}'] for s in seat]][:, None, None, None]
lead = (own[:, :, 0] - own[:, :, 1]).mean(1); hit = 100. * ((own[:, :, 0] > 0).astype(float) - (own[:, :, 1] > 0)).mean(1); low = 100. * ((own[:, :, 0] <= -1000).astype(float) - (own[:, :, 1] <= -1000)).mean(1)
w = c('differing') / np.minimum(c('differing'), 8); _, wall = np.unique(c('wall'), return_inverse=True); W = wall.max() + 1
g = np.random.default_rng(13); B = np.stack([np.bincount(g.integers(0, W, W), minlength=W) for _ in range(3000)]).astype(float)


def ci(v, k):
    x, y = np.bincount(wall, np.where(k, v, 0) * w, W), np.bincount(wall, k * w, W)
    return [round(float(q), 1) for q in (x.sum() / y.sum(), *np.percentile((B @ x) / (B @ y), [2.5, 97.5]))]


quiet = (c('riichi') == 0) & (c('open2') == 0); same = np.abs(c('d_risk')) < 20; far = c('shanten') >= 2
G = {'all': np.ones(n, bool), 'quiet': quiet, 'threat': ~quiet, 'riichi': c('riichi') > 0, 'quiet same danger': quiet & same, 'quiet other': quiet & ~same}
q = quiet & same
G |= {f'quiet same | rule {a}': q & (kr == a) & (kb != a) for a in ('value', 'guest', 'terminal', '28', '3-7', 'bonus')}
G |= {f'quiet same | black {a}': q & (kb == a) & (kr != a) for a in ('value', 'guest', 'terminal', '28', '3-7', 'bonus')}
G |= {'quiet same | same kind': q & (kb == kr), 'quiet same | value kept, terminal out': q & (kr == 'value') & (kb == 'terminal'), 'quiet same | value kept, guest out': q & (kr == 'value') & (kb == 'guest'),
      'quiet same | far': q & far, 'quiet same | near': q & ~far, 'quiet same | value or bonus kept': q & np.isin(kr, ['value', 'bonus']) & ~np.isin(kb, ['value', 'bonus'])}
G['quiet same | rest'] = q & ~G['quiet same | value or bonus kept']
total = (lead * w[:, None]).sum(0); out = {}
print('group | n | % of positions | % of all lead | M-Deep on | rule on | gains points %-pts, loses 1000+ %-pts (M-Deep on)')
for name, k in G.items():
    out[name] = r = dict(n=int(k.sum()), share=round(100 * float((w * k).sum() / w.sum()), 1), of_lead=[round(100 * float((lead[k, j] * w[k]).sum() / total[j]), 1) for j in (0, 1)], strong=ci(lead[:, 0], k), rule=ci(lead[:, 1], k), wins=ci(hit[:, 0], k), losses=ci(low[:, 0], k))
    print(f'{name:40s} {r["n"]:6d} {r["share"]:5.1f} {r["of_lead"]} {r["strong"]} {r["rule"]} {r["wins"]} {r["losses"]}')
json.dump(out, open(RUN / 'swaps.json', 'w'), indent=1)
