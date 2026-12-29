"""Read the finished ladder. Agreement on the black box's own test positions, and paired placement by wall."""
import json, sys
from pathlib import Path
import numpy as np
from ladder import ARMS, BASE, COL, CTX, EXTRA, NAMES, OUT, RULES, load_rows, read, save
RNG = np.random.default_rng(20261222)
B = 4000


def boot(v):
    """Mean and 95% interval over the first axis."""
    idx = RNG.integers(len(v), size=(B, len(v)))
    return [float(v.mean()), *np.quantile(v[idx].mean(1), [.025, .975]).tolist()]


def matches():
    blocks = sorted({p.name[:4] for p in (OUT / 'play').glob('*.json')})
    full = [b for b in blocks if all((OUT / 'play' / f'{b}_{a}.json').exists() for a in ARMS)]
    rank, stat, same = {}, {}, {}
    walls = None
    for a in ARMS:
        rows, st, s = [], [], np.zeros(2)
        for b in full:
            d = read(OUT / 'play' / f'{b}_{a}.json')
            m = d['matches']
            rows += [(x['wall'], x['rot'], x['rank'], x['score']) for x in m]
            st += [[x['hands'], *x['stats']] for x in m]
            s += [d['same'], d['choices']]
        r = np.array(rows)
        assert len(r) == len({(w, k) for w, k, *_ in rows})
        r = r[np.lexsort((r[:, 1], r[:, 0]))]
        assert walls is None or np.array_equal(walls, r[:, :2])
        walls = r[:, :2]
        rank[a] = r[:, 2].reshape(-1, 4).mean(1)
        t = np.array(st).sum(0)
        stat[a] = dict(mean_rank=float(r[:, 2].mean()), mean_score=float(r[:, 3].mean()), win=float(t[1] / t[0]), dealin=float(t[5] / t[0]),
                       riichi=float(t[7] / t[0]), call=float(t[10] / t[0]), points_per_dealin=float(t[6] / max(t[5], 1)),
                       points_per_win=float(t[4] / max(t[1], 1)), agrees_in_play=float(s[0] / s[1]) if s[1] else None)
    return full, rank, stat


def agreement():
    d = load_rows(sorted((OUT / 'test').glob('*.npz')))
    fit = read(OUT / 'fit.json')
    i = np.arange(len(d['act']))
    y = (d['tile'] == d['act'][:, None]).argmax(1)
    out = {}
    per = {}
    for n, r in fit['rules'].items():
        s = np.where(d['legal'], d['x'].astype('d') @ np.array(r['weights']) - 1e-7 * d['tile'], -np.inf)
        order = np.argsort(-s, 1, kind='stable')
        hit = BASE[d['tile'][i, order[:, 0]]] == BASE[d['act']]
        m = s.max(1)
        nll = np.log(np.exp(s - m[:, None]).sum(1)) - (s[i, y] - m)
        top3 = (order[:, :3] == y[:, None]).any(1)
        k = np.bincount(d['block'])
        g = lambda v: np.bincount(d['block'], v) / k
        out[n] = dict(top1=boot(g(hit)), top3=boot(g(top3)), nll=boot(g(nll)))
        per[n] = hit
    c = {k: d['ctx'][:, j] for j, k in enumerate(CTX)}
    groups = {'all': i >= 0, 'riichi': c['riichi'] > 0, 'no riichi, two calls': (c['riichi'] == 0) & (c['open2'] > 0),
              'quiet, turn 1-6': (c['riichi'] == 0) & (c['open2'] == 0) & (c['turn'] <= 6),
              'quiet, turn 7+': (c['riichi'] == 0) & (c['open2'] == 0) & (c['turn'] > 6),
              'tenpai': c['shanten'] == 0, '1 away': c['shanten'] == 1, '2+ away': c['shanten'] >= 2,
              'last hand': c['round'] >= 7}
    where = {g: dict(n=int(m.sum()), **{n: float(per[n][m].mean()) for n in per}) for g, m in groups.items()}
    return len(i), out, where


if __name__ == '__main__':
    full, rank, stat = matches()
    n, agree, where = agreement()
    steps = dict(defence=('basic', 'attack'), reading=('reading', 'basic'), price=('reading+price', 'reading'), craft=('reading+craft', 'reading'),
                 both=('reading+both', 'reading'), price_after_craft=('reading+both', 'reading+craft'), craft_after_price=('reading+both', 'reading+price'),
                 remaining=('black', 'reading+both'), total=('black', 'attack'), above_reading=('black', 'reading'))
    gains = {k: boot(rank[b] - rank[a]) for k, (a, b) in steps.items()}         # positive: first arm places better
    save(OUT / 'report.json', dict(blocks=len(full), matches_per_arm=len(rank['black']) * 4, gains=gains, arms=stat, test_choices=n, agreement=agree, where=where))
    print('blocks', len(full), 'matches per arm', len(rank['black']) * 4)
    for a in ARMS:
        s = stat[a]
        print('%-14s rank %.4f win %.2f dealin %.2f riichi %.1f call %.1f in-play agree %s' % (a, s['mean_rank'], 100 * s['win'], 100 * s['dealin'], 100 * s['riichi'], 100 * s['call'], s['agrees_in_play']))
    for k, v in gains.items():
        print('%-18s %+.4f [%+.4f, %+.4f]' % (k, *v))
    print('test choices', n)
    for k, v in agree.items():
        print('%-22s top1 %.4f top3 %.4f nll %.4f' % (k, v['top1'][0], v['top3'][0], v['nll'][0]))
    for g, v in where.items():
        print('%-22s n=%d ' % (g, v['n']) + ' '.join('%s %.3f' % (a, v[a]) for a in RULES))
    w = read(OUT / 'fit.json')['rules']['reading+both']['weights']
    print({k: round(x, 3) for k, x in zip(NAMES, w) if x})
