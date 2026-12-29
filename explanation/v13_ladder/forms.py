"""Same inputs, same training, same choices. Only the way the inputs may be combined differs.   (exploratory)

    python forms.py fit SEED        # train every form on record/, agreement on probe/
    python forms.py restore LO HI   # features of the forked positions, from their stored hands
    python forms.py report
sum     one weight per input, the written terms included
curves  one free curve per input, added up
pairs   curves, plus an interaction for every pair of inputs
tile    any combination of the inputs of one tile and the situation
table   the same, and the tile is compared with the other tiles in hand
"""
import json, sys, time
import numpy as np, torch
import ladder as L
from ladder import BASE, CTX, OUT
from where import COLS, Net, join
FORMS = ('sum', 'curves', 'pairs', 'tile', 'table'); DST = OUT / 'forms'; A = torch.nn.SiLU


class Form(torch.nn.Module):
    def __init__(self, kind, k, h=192, e=32, d=16):
        super().__init__(); self.kind = kind; self.register_buffer('mu', torch.zeros(k)); self.register_buffer('sd', torch.ones(k)); N = torch.nn
        self.lin = N.Linear(k, 1, bias=False)
        if kind in ('curves', 'pairs'): self.a, self.b, self.c = N.Parameter(torch.randn(k, e)), N.Parameter(2 * torch.randn(k, e)), N.Parameter(.05 * torch.randn(k, e, 1 + d * (kind == 'pairs')))
        if kind in ('tile', 'table'): self.enc = N.Sequential(N.Linear(k, h), A(), N.Linear(h, h), A()); self.out = N.Sequential(N.Linear(h * (3 if kind == 'table' else 1), h), A(), N.Linear(h, 1))

    def forward(self, x, legal):
        x = ((x - self.mu) / self.sd).clamp(-8, 8); s = self.lin(x)[..., 0]
        if self.kind in ('curves', 'pairs'):
            v = torch.einsum('ntke,keo->ntko', torch.nn.functional.silu(x[..., None] * self.a + self.b), self.c); s = s + v[..., 0].sum(2)
            if self.kind == 'pairs': v = v[..., 1:]; s = s + .5 * (v.sum(2) ** 2 - (v ** 2).sum(2)).sum(-1)
        if self.kind in ('tile', 'table'):
            z = self.enc(x)
            if self.kind == 'table': m = legal[:, :, None]; q = [(z * m).sum(1, True) / m.sum(1, True), z.masked_fill(~m, -1e9).amax(1, True)]; z = torch.cat([z, *[u.expand_as(z) for u in q]], 2)
            s = s + self.out(z)[..., 0]
        return s.masked_fill(~legal, -torch.inf)


@torch.inference_mode()
def score(n, x, g): return torch.cat([torch.log_softmax(n(x[a:a + 8192], g[a:a + 8192]), 1) for a in range(0, len(x), 8192)]).cpu().numpy()


def fit(seed, epochs=14):
    from residual import data, hit
    DST.mkdir(exist_ok=True); dev = 'cuda:0'; d, t = data('record'), data('probe'); X = lambda q: (torch.as_tensor(join(q['x'], q['ctx']), device=dev), torch.as_tensor(q['legal'], device=dev))
    (x, g), (u, v) = X(d), X(t); y = torch.as_tensor(d['y'], device=dev); mu, sd = x[g].mean(0), x[g].std(0).clamp_min(1e-6); q = t['ctx'][:, CTX.index('riichi')] > 0; quiet = ~q & (t['ctx'][:, CTX.index('open2')] == 0)
    w, _ = L.fit_one(np.concatenate([d['x'], d['ctx'][:, None, :1].repeat(14, 1)], 2), d['legal'], d['y'], COLS, dev); p = np.where(t['legal'], t['x'][:, :, COLS].astype('d') @ w - 1e-7 * t['tile'], -np.inf); p = torch.log_softmax(torch.as_tensor(p), 1).numpy()
    h = hit(t, p); np.save(DST / f'sum_{seed}.npy', p.astype('f')); np.save(DST / 'sum_w.npy', w); print(seed, 'sum, exact fit', 'all %.2f quiet %.2f riichi %.2f' % tuple(100 * h[m].mean() for m in (h >= 0, quiet, q)), 'loss %.4f' % -p[np.arange(len(p)), t['y']].mean(), flush=True)
    for kind in FORMS[1:]:
        t0 = time.time(); torch.manual_seed(seed); n = Form(kind, x.shape[2]).to(dev); n.mu.copy_(mu); n.sd.copy_(sd); o = torch.optim.AdamW(n.parameters(), 2e-3, weight_decay=1e-3); s = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=epochs * (len(y) // 2048 + 1))
        for _ in range(epochs):
            for i in torch.randperm(len(y), device=dev).split(2048): l = torch.nn.functional.cross_entropy(n(x[i], g[i]), y[i]); o.zero_grad(set_to_none=True); l.backward(); o.step(); s.step()
        n.eval(); p = score(n, u, v); h = hit(t, p); torch.save(n.state_dict(), DST / f'{kind}_{seed}.pt'); np.save(DST / f'{kind}_{seed}.npy', p.astype('f'))
        print(seed, kind, 'all %.2f quiet %.2f riichi %.2f' % tuple(100 * h[m].mean() for m in (h >= 0, quiet, q)), 'loss %.4f' % -p[np.arange(len(p)), t['y']].mean(), '%.0fs' % (time.time() - t0), flush=True)


def restore(lo, hi):
    from ladder import READERS, ROOT, features, load_libriichi, load_predictor
    from concurrent.futures import ThreadPoolExecutor
    PS = load_libriichi().state.PlayerState; dev = 'cuda:0'; DST.mkdir(exist_ok=True); rd = {k: load_predictor(ROOT / 'explanation/runs/a_20261221/weights' / f'{k}.pt', dev)[0] for k in READERS}
    def one(a):
        p, s = a; q = PS(int(s))
        for line in p.split('\n'): q.update(line)
        o, m = q.encode_obs(4, False); return np.asarray(o, 'f'), np.asarray(m)[:37]
    for b in range(lo, hi):
        f = DST / f'fork_{b:04d}.npz'
        if f.exists(): continue
        t0 = time.time(); z = np.load(OUT / f'fork/{b:04d}.npz'); c = {k: j for j, k in enumerate(z['cols'])}; r = z['rows']; xs, cs, ls = [], [], []; jobs = list(zip([str(p) for p in z['prefix']], r[:, c['seat']]))
        for a in range(0, len(jobs), 200):
            w = [one(j) for j in jobs[a:a + 200]]; o, m = np.stack([i[0] for i in w]), np.stack([i[1] for i in w])
            with torch.inference_mode(): t = torch.as_tensor(o, device=dev); ron = {k: v.predict_probs(t)['ron'].cpu().numpy() for k, v in rd.items()}
            x, k = features(o, m, ron); xs.append(x); cs.append(k); ls.append(m)
        x, k, m = map(np.concatenate, (xs, cs, ls)); i = np.arange(len(r)); B, Q = r[:, c['black']].astype(int), r[:, c['rule']].astype(int); e = 1000 * (x[i, B] - x[i, Q])
        print(b, len(r), 'largest mismatch ev %.3f risk %.3f' % tuple(np.abs(e[:, L.COL[n]] - r[:, c[v]]).max() for n, v in (('ev', 'd_ev'), ('risk1', 'd_risk'))), '%.0fs' % (time.time() - t0), flush=True)
        ids = np.argsort(~m, 1, kind='stable')[:, :14]; np.savez_compressed(f, x=x[i[:, None], ids].astype('f'), legal=m[i[:, None], ids], tile=ids.astype('i1'), ctx=k)


def report():
    """Agreement on probe/, then the points kept at the forked positions when a form picks between the two tiles played out there."""
    import contextlib, io
    from residual import data, hit
    with contextlib.redirect_stdout(io.StringIO()): from swaps import lead, w, wall, W, B, quiet, c, black, rule
    dev = 'cuda:0'; t = data('probe'); ri = c('riichi') > 0; G = dict(all=ri | True, quiet=quiet, riichi=ri); tr = t['ctx'][:, CTX.index('riichi')] > 0; TG = dict(all=tr | True, quiet=~tr & (t['ctx'][:, CTX.index('open2')] == 0), riichi=tr)
    z = [np.load(DST / f'fork_{b:04d}.npz') for b in range(96)]; x, g, tile, k = [np.concatenate([a[n] for a in z]) for n in ('x', 'legal', 'tile', 'ctx')]; assert len(x) == len(w)
    at = [((tile == v[:, None]) & g).argmax(1) for v in (black, rule)]; i = np.arange(len(x)); u, v = torch.as_tensor(join(x, k), device=dev), torch.as_tensor(g, device=dev); out = {}; _, tb = np.unique(t['block'], return_inverse=True); TB = np.random.default_rng(13).multinomial(tb.max() + 1, np.ones(tb.max() + 1) / (tb.max() + 1), 4000).astype(float)
    band = lambda q, d, S, T: [float(q.sum() / d.sum()), *np.percentile((S @ q) / (S @ d), [2.5, 97.5]).tolist()]
    P = {}; A = {}
    for f in FORMS:
        P[f], A[f] = [], []
        for s in range(3):
            if f == 'sum': y = np.where(g, x[:, :, COLS].astype('d') @ np.load(DST / 'sum_w.npy'), -np.inf)
            else: n = Form(f, u.shape[2]).to(dev); n.load_state_dict(torch.load(DST / f'{f}_{s}.pt', weights_only=True)); y = score(n.eval(), u, v)
            P[f].append(y[i, at[0]] > y[i, at[1]]); A[f].append(hit(t, np.load(DST / f'{f}_{s}.npy').astype('d') if f != 'sum' else np.load(DST / 'sum_1.npy').astype('d')))
        P[f], A[f] = np.mean(P[f], 0), np.mean(A[f], 0)
    for m, q in G.items():
        d = np.bincount(wall, w * q, W); out[m] = dict(full={('M-Deep on', 'rule on')[j]: band(np.bincount(wall, w * q * lead[:, j], W), d, B, W) for j in (0, 1)}); print(m, 'lead', out[m]['full'])
        for a, f in enumerate(FORMS):
            r = out[m][f] = dict(agree=band(100. * np.bincount(tb, A[f] * TG[m]), 1. * np.bincount(tb, TG[m]), TB, 0), prefers=band(100. * np.bincount(wall, w * q * P[f], W), d, B, W)); prev = FORMS[a - 1] if a else None
            for j, o in enumerate(('M-Deep on', 'rule on')):
                r[o] = band(np.bincount(wall, w * q * lead[:, j] * P[f], W), d, B, W); r[o + ', share'] = band(100 * np.bincount(wall, w * q * lead[:, j] * P[f], W), np.bincount(wall, w * q * lead[:, j], W), B, W)
                if prev: r[o + ', step'] = band(np.bincount(wall, w * q * lead[:, j] * (P[f] - P[prev]), W), d, B, W)
            if prev: r['agree, step'] = band(100. * np.bincount(tb, (A[f] - A[prev]) * TG[m]), 1. * np.bincount(tb, TG[m]), TB, 0)
            print('  %-7s' % f, {n: np.round(e, 1).tolist() for n, e in r.items()})
    json.dump(out, open(OUT / 'forms.json', 'w'), indent=1)


if __name__ == '__main__': dict(fit=fit, restore=restore, report=report)[sys.argv[1]](*map(int, sys.argv[2:]))
