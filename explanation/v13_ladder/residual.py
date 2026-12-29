"""What is left after the full rule? Explore on the recorded games, confirm on the test walls.

mlp   same named facts, free nonlinear combination: separates "combined too simply" from "facts we did not list"
gaps  what the black box takes and gives up where it leaves the full rule, by situation
"""
import sys
import numpy as np
import torch
from ladder import BASE, COL, CTX, NAMES, OUT, columns, load_rows, read, save
from ladder import PRICE, CRAFT


def data(kind):
    d = load_rows(sorted((OUT / kind).glob('*.npz')))
    d['y'] = (d['tile'] == d['act'][:, None]).argmax(1)
    return d


def linear(d, name='reading+both'):
    w = np.array(read(OUT / 'fit.json')['rules'][name]['weights'])
    return np.where(d['legal'], d['x'].astype('d') @ w - 1e-7 * d['tile'], -np.inf)


def mlp(d, train, dev, seed=0, epochs=14):
    """Scores each candidate from its facts, the situation and the other candidates (mean and max pooling)."""
    torch.manual_seed(seed)
    cols = columns(['attack', 'basic', 'reading', *PRICE, *CRAFT])
    x = torch.as_tensor(np.concatenate([d['x'][:, :, cols], np.repeat(d['ctx'][:, None], 14, 1)], 2), device=dev)
    lg = torch.as_tensor(d['legal'], device=dev)
    y = torch.as_tensor(d['y'], device=dev)
    tr = torch.as_tensor(np.flatnonzero(train), device=dev)
    mu, sd = x[tr][lg[tr]].mean(0), x[tr][lg[tr]].std(0).clamp_min(1e-6)
    x = ((x - mu) / sd).clamp(-8, 8)
    k, h = x.shape[2], 192
    act = torch.nn.SiLU
    enc = torch.nn.Sequential(torch.nn.Linear(k, h), act(), torch.nn.Linear(h, h), act()).to(dev)
    out = torch.nn.Sequential(torch.nn.Linear(3 * h, h), act(), torch.nn.Linear(h, 1)).to(dev)

    def score(i):
        z, m = enc(x[i]), lg[i][:, :, None]
        mean = (z * m).sum(1, True) / m.sum(1, True)
        top = z.masked_fill(~m, -1e9).amax(1, True)
        return out(torch.cat([z, mean.expand_as(z), top.expand_as(z)], 2)).squeeze(2).masked_fill(~lg[i], -torch.inf)
    par = [*enc.parameters(), *out.parameters()]
    opt = torch.optim.AdamW(par, 2e-3, weight_decay=1e-3)
    steps = epochs * (len(tr) // 2048 + 1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for _ in range(epochs):
        for i in tr[torch.randperm(len(tr), device=dev)].split(2048):
            loss = torch.nn.functional.cross_entropy(score(i), y[i])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        return torch.cat([score(i) for i in torch.arange(len(y), device=dev).split(8192)]).cpu().numpy()


def hit(d, s):
    return BASE[d['tile'][np.arange(len(s)), s.argmax(1)]] == BASE[d['act']]


def gaps(d, s, where):
    i = np.arange(len(s))
    r, b = s.argmax(1), d['y']
    differ = (BASE[d['tile'][i, r]] != BASE[d['act']]) & where
    g = lambda n: (d['x'][i, b, COL[n]] - d['x'][i, r, COL[n]])[differ]
    risk, ev, win, keep = g('risk1') * 1000, g('ev') * 1000, g('win') * 100, g('keep')
    return dict(n=int(where.sum()), differ=float(differ.sum() / where.sum()), share=float(differ.sum()), d_risk=float(risk.mean()), d_ev=float(ev.mean()),
                d_win=float(win.mean()), safer=float((risk < -20).mean()), riskier=float((risk > 20).mean()),
                steps_back=float((keep < 0).mean()), steps_up=float((keep > 0).mean()))


def situations(d):
    c = {k: d['ctx'][:, j] for j, k in enumerate(CTX)}
    thr = np.where(c['riichi'] > 0, 2, np.where(c['open2'] > 0, 1, 0))
    out = {'all': np.ones(len(thr), bool)}
    for t, tn in enumerate(['quiet', 'two calls', 'riichi']):
        for lo, hi, sn in [(0, 0, 'tenpai'), (1, 1, '1 away'), (2, 2, '2 away'), (3, 6, '3+ away')]:
            for a, z, pn in ([(0, 6, 't1-6'), (6, 19, 't7+')] if t == 0 else [(0, 19, '')]):
                out[f'{tn} {sn} {pn}'.strip()] = (thr == t) & (c['shanten'] >= lo) & (c['shanten'] <= hi) & (c['turn'] > a if a else c['turn'] >= 0) & (c['turn'] <= z)
    return out


if __name__ == '__main__':
    kind, dev = sys.argv[1], f'cuda:{sys.argv[2]}'
    d = data(kind)
    val = d['block'] % 4 == 3 if kind == 'record' else np.ones(len(d['y']), bool)
    s = linear(d)
    print(kind, len(d['y']), 'choices, evaluated on', int(val.sum()))
    print('full linear rule', round(hit(d, s)[val].mean(), 4))
    if kind == 'record':
        m = mlp(d, ~val, dev)
        print('same facts, free combination', round(hit(d, m)[val].mean(), 4))
    for n, w in situations(d).items():
        w = w & val
        if w.sum() < 300:
            continue
        g = gaps(d, s, w)
        print('%-20s n %6d differ %.3f | risk %+7.1f ev %+7.1f win%% %+5.2f | safer %.2f riskier %.2f | gives up shanten %.2f keeps it %.2f' % (
            n, g['n'], g['differ'], g['d_risk'], g['d_ev'], g['d_win'], g['safer'], g['riskier'], g['steps_back'], g['steps_up'])
            + (' | free %.3f' % (1 - hit(d, m)[w].mean()) if kind == 'record' else ''))
