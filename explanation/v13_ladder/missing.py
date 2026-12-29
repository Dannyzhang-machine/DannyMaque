"""Which facts are missing? The same small network gets our named facts, then also the raw hand, then also the rivers.

    python missing.py VARIANT GPU [seed]     # facts, facts+hand, facts+river, facts+hand+river ; or curve
Trains on probe blocks 0-17, evaluates on 18-23 (walls never shared). Curve trains the facts-only network on more games.
"""
import sys
import numpy as np
import torch
from ladder import BASE, OUT, columns, PRICE, CRAFT
from residual import data, hit, linear, mlp, situations

SIT = ['all', 'quiet 3+ away t1-6', 'quiet 2 away t1-6', 'quiet 1 away t1-6', 'quiet 1 away t7+', 'riichi 1 away', 'riichi 2 away', 'riichi 3+ away']


def around(v, tile):
    """Counts of v [n,34] on the candidate tile and four places to each side, same suit only."""
    pad = np.zeros((len(v), 34 + 1), 'f'); pad[:, :34] = v
    t = BASE[tile].astype(int)
    out = []
    for s in range(-4, 5):
        u = t + s
        ok = (u >= 0) & (u < 27) & (t < 27) & (u // 9 == t // 9) | (s == 0)
        out.append(np.take_along_axis(pad, np.where(ok, u, 34), 1))
    return np.stack(out, 2)


if __name__ == '__main__':
    var, dev, seed = sys.argv[1], f'cuda:{sys.argv[2]}', int(sys.argv[3]) if len(sys.argv) > 3 else 0
    torch.set_num_threads(2)
    if var == 'curve':
        d, r = data('test'), data('record')
        val = d['block'] >= 72
        for m in (12, 24, 72):
            tr = d['block'] < m
            print('facts, trained on', m, 'blocks', round(hit(d, mlp(d, tr, dev, seed))[val].mean(), 4), flush=True)
        sys.exit()
    d = data('probe')
    fs = sorted((OUT / 'probe').glob('*.npz'))
    get = lambda k: np.concatenate([np.load(p)[k] for p in fs]).astype('f')
    add, glob = [], []
    one = np.eye(34, dtype='f')[BASE[d['tile']]]
    if var != 'facts':
        add.append(one)
    if 'hand' in var:
        h = get('hand'); dora = get('dora')
        add += [around(h, d['tile']), around(dora, d['tile'])]; glob += [h, dora]
    if 'river' in var:
        r = get('river')
        add += [around(r[:, k], d['tile']) for k in range(4)]; glob.append(r.reshape(len(r), -1))
    ext = np.concatenate([d['x'], *add, *[np.repeat(g[:, None], 14, 1) for g in glob]], 2) if add else d['x']
    d['x'], x0 = ext, d['x']
    import residual
    base = columns(['attack', 'basic', 'reading', *PRICE, *CRAFT])
    residual.columns = lambda g: base + list(range(x0.shape[2], ext.shape[2]))
    tr = d['block'] < 18
    s = mlp(d, tr, dev, seed, epochs=10)
    ok = hit(d, s)
    val = ~tr
    sit = situations(d)
    print(f'{var:18s} seed {seed} train {ok[tr].mean():.3f} | ' + ' '.join(f'{k}:{ok[val & sit[k]].mean():.3f}' for k in SIT), flush=True)
