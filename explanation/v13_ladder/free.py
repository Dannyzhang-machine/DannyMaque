"""Same facts, written by hand or combined by a small learned network. Finishes the free arm of where.py.

    python free.py play LO HI GPU [OUT]
    python free.py report
"""
import json, sys
import numpy as np
import where as W
from ladder import OUT, WALLS, read, save
W.ARMS = ['free']


def report(B=96):
    arms = {'reading': 'play', 'reading+both': 'play', 'free': 'where', 'black': 'play'}
    raw = {a: [read(OUT / d / f'{b:04d}_{a}.json') for b in range(B)] for a, d in arms.items()}
    assert all(len(z['matches']) == 4 * WALLS for v in raw.values() for z in v)
    ids = {a: [(m['wall'], m['rot']) for z in v for m in z['matches']] for a, v in raw.items()}
    assert all(v == ids['black'] for v in ids.values()), 'arms are not on the same walls'
    r = {a: np.array([m['rank'] for z in v for m in z['matches']], 'd').reshape(-1, 4).mean(1) for a, v in raw.items()}
    n = len(r['black']); g = np.random.default_rng(13)
    boot = np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(4000)]) / n
    ci = lambda v: [round(float(v.mean()), 4), *np.percentile(boot @ v, [2.5, 97.5]).round(4).tolist()]
    def part(a, b):
        return [round(float(a.mean() / b.mean()), 3), *np.percentile((boot @ a) / (boot @ b), [2.5, 97.5]).round(3).tolist()]
    gap = r['reading'] - r['black']; left = r['reading+both'] - r['black']
    out = dict(walls=n, matches=4 * n, rank={a: round(float(v.mean()), 4) for a, v in r.items()},
               agreement=sum(z['same'] for z in raw['free']) / sum(z['choices'] for z in raw['free']),
               behind_black={a: ci(v - r['black']) for a, v in r.items() if a != 'black'},
               learned_minus_written=ci(r['reading+both'] - r['free']), written_minus_reading=ci(r['reading'] - r['reading+both']),
               share_of_what_writing_left=part(r['reading+both'] - r['free'], left),
               share_of_reading_gap=dict(written=part(r['reading'] - r['reading+both'], gap), learned=part(r['reading'] - r['free'], gap)))
    old = [b for b in range(B) if (OUT / 'where' / f'{b:04d}_far.json').exists()]
    k = np.isin(np.arange(n) // WALLS, old)
    out['learned_minus_written_by_part'] = dict(first_run=float((r['reading+both'] - r['free'])[k].mean()), added=float((r['reading+both'] - r['free'])[~k].mean()))
    save(OUT / 'free_report.json', out); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    m, *a = sys.argv[1:]
    if m == 'play': W.play(*map(int, a[:3]), *a[3:])
    else: report()
