"""Where does the remaining gap between the full rule and the black box come from? Same walls as the first round.

    python where.py fit GPU              # network with the same named facts, trained on record/ only
    python where.py play LO HI GPU [OUT]
    python where.py report

free    the same facts as the full rule, freely combined, everywhere
far     full rule only when nobody threatens and the hand is two or more away; black box elsewhere
near    full rule only when nobody threatens and the hand is at most one away
threat  full rule only when an opponent is in riichi or has two calls
The last three split every discard into three disjoint parts.
"""
import json, sys, time
import numpy as np
import torch
import ladder as L
from ladder import BASE, KAN_SELECT_ROW, KEY, ORIGIN, OUT, WALLS, block, columns, digest, features, load_libriichi, read, save, setup, PRICE, CRAFT

ARMS = ['free', 'far', 'near', 'threat']
COLS = columns(['attack', 'basic', 'reading', *PRICE, *CRAFT])
SEEDS = 3


class Net(torch.nn.Module):
    def __init__(self, k, h=192):
        super().__init__()
        A = torch.nn.SiLU
        self.enc = torch.nn.Sequential(torch.nn.Linear(k, h), A(), torch.nn.Linear(h, h), A())
        self.out = torch.nn.Sequential(torch.nn.Linear(3 * h, h), A(), torch.nn.Linear(h, 1))
        self.register_buffer('mu', torch.zeros(k)); self.register_buffer('sd', torch.ones(k))

    def forward(self, x, legal):
        z, m = self.enc(((x - self.mu) / self.sd).clamp(-8, 8)), legal[:, :, None]
        mean = (z * m).sum(1, True) / m.sum(1, True)
        top = z.masked_fill(~m, -1e9).amax(1, True)
        return self.out(torch.cat([z, mean.expand_as(z), top.expand_as(z)], 2)).squeeze(2).masked_fill(~legal, -torch.inf)


def join(x, ctx):
    return np.concatenate([x[:, :, COLS], np.repeat(ctx[:, None], x.shape[1], 1)], 2)


def fit(gpu):
    from residual import data, hit
    dev, d, nets = f'cuda:{gpu}', data('record'), []
    x = torch.as_tensor(join(d['x'], d['ctx']), device=dev)
    lg, y = torch.as_tensor(d['legal'], device=dev), torch.as_tensor(d['y'], device=dev)
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        net = Net(x.shape[2]).to(dev)
        net.mu.copy_(x[lg].mean(0)); net.sd.copy_(x[lg].std(0).clamp_min(1e-6))
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
        epochs = 14
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * (len(y) // 2048 + 1))
        for _ in range(epochs):
            for i in torch.randperm(len(y), device=dev).split(2048):
                loss = torch.nn.functional.cross_entropy(net(x[i], lg[i]), y[i])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        nets.append({k: v.cpu() for k, v in net.state_dict().items()})
    torch.save(nets, OUT / 'free.pt')
    t = data('probe')
    s = score(load_nets(dev), join(t['x'], t['ctx']), t['legal'], dev)
    print('agreement on test walls 0-23', round(hit(t, s).mean(), 4))


def load_nets(dev):
    nets = []
    for sd in torch.load(OUT / 'free.pt', weights_only=True):
        n = Net(len(sd['mu'])).to(dev); n.load_state_dict(sd); nets.append(n.eval())
    return nets


@torch.inference_mode()
def score(nets, x, legal, dev):
    out = []
    for a in range(0, len(x), 8192):
        u, m = torch.as_tensor(x[a:a + 8192], device=dev, dtype=torch.float32), torch.as_tensor(legal[a:a + 8192], device=dev)
        out.append(sum(torch.log_softmax(n(u, m), 1) for n in nets).cpu().numpy())
    return np.concatenate(out)


class Mixed(L.Seat):
    def react_batch(self, obs, masks, inv):
        a, q, m, g = self.black.react_batch(obs, masks, inv)
        mk, act = np.stack(masks), np.asarray(a)
        kan = np.array([x[KAN_SELECT_ROW, 0] > .5 for x in obs])
        ids = np.flatnonzero((act < 37) & ~kan & (mk[:, :37].sum(1) >= 2))
        if len(ids):
            o, legal = np.stack([obs[i] for i in ids]).astype('f'), mk[ids, :37]
            f, ctx = features(o, legal, self.risk(o, ('L0', 'L1') if self.arm == 'free' else ('L1',)))
            threat, near = (ctx[:, 4] > 0) | (ctx[:, 5] > 0), ctx[:, 1] <= 1
            use = dict(free=np.ones(len(ids), bool), threat=threat, near=~threat & near, far=~threat & ~near)[self.arm]
            if self.arm == 'free':
                new = score(self.nets, join(f, ctx), legal, self.device).argmax(1)
            else:
                new = np.where(legal, f.astype('d') @ self.w - 1e-7 * np.arange(37), -np.inf).argmax(1)
            assert legal[np.arange(len(ids)), new].all()
            self.n += len(ids); self.used += int(use.sum())
            self.same += int((BASE[new] == BASE[act[ids]])[use].sum())
            a = list(a)
            for i, v in zip(ids[use], new[use]):
                a[i] = int(v)
        return a, q, m, g


def play(lo, hi, gpu, out='where'):
    dst = OUT / out
    dst.mkdir(exist_ok=True)
    c = dict(script=digest(__file__), ladder=digest(L.__file__), first=read(OUT / 'play_config.json'), free=digest(OUT / 'free.pt'))
    cfg = dst / 'config.json'
    if cfg.exists(): assert read(cfg) == json.loads(json.dumps(c)), 'different code or inputs'
    else: save(cfg, c)
    seat, rival = setup(gpu)
    seat = Mixed(seat.black, seat.readers, seat.device)
    seat.nets = load_nets(seat.device)
    w = np.array(read(OUT / 'fit.json')['rules']['reading+both']['weights'])
    table = load_libriichi().arena.Table()
    for b in range(lo, hi):
        for arm in ARMS:
            p = dst / f'{b:04d}_{arm}.json'
            if p.exists(): continue
            t = time.time()
            seat.reset(w, False); seat.arm, seat.used = arm, 0
            res = block(table, seat, rival, ORIGIN['play'] + b * WALLS)
            save(p, dict(arm=arm, block=b, seconds=time.time() - t, choices=seat.n, used=seat.used, same=seat.same, matches=res))
        print(time.ctime(), 'block', b, 'done', flush=True)


def report():
    n = len(list((OUT / 'where').glob('*_free.json')))
    raw = {a: [read(OUT / ('where' if a in ARMS else 'play') / f'{b:04d}_{a}.json') for b in range(n)] for a in [*ARMS, 'reading+both', 'black']}
    r = {a: np.array([m['rank'] for z in v for m in z['matches']]).reshape(-1, 4).mean(1) for a, v in raw.items()}
    g = np.random.default_rng(13)
    boot = g.integers(0, n * WALLS, (4000, n * WALLS))
    ci = lambda v: [float(v.mean()), *np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist()]
    out = dict(blocks=n, rank={a: float(v.mean()) for a, v in r.items()}, use={a: [sum(z[k] for z in raw[a]) for k in ('choices', 'used', 'same')] for a in ARMS})
    lost = {a: r[a] - r['black'] for a in r if a != 'black'}
    out['loss'] = {a: ci(v) for a, v in lost.items()}
    out['free_gain'] = ci(r['reading+both'] - r['free'])
    out['parts_minus_whole'] = ci(lost['far'] + lost['near'] + lost['threat'] - lost['reading+both'])
    for x, y in [('far', 'near'), ('far', 'threat'), ('near', 'threat')]:
        out[f'{x}-{y}'] = ci(lost[x] - lost[y])
    save(OUT / 'where_report.json', out)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    m, *a = sys.argv[1:]
    if m == 'play': play(*map(int, a[:3]), *a[3:])
    elif m == 'fit': fit(int(a[0]))
    else: report()
