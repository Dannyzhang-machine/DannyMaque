"""What does a strong black box use beyond a rule that reads hands?

One seat plays against three copies of M-DQN. Calls, kans, riichi declarations and wins always come from
the black box (M-Deep). Only its discard is replaced, by a linear score over named terms. Each rule is
fitted to the black box's discards on training walls and then plays fresh walls. No continuations.

    python ladder.py record  --lo 0 --hi 24 --gpu 0      # black box plays, features and choices are stored
    python ladder.py fit                                  # one conditional logit per rule
    python ladder.py play    --lo 0 --hi 60 --gpu 0      # every arm on the same fresh walls
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
import torch
from common import (BASE, KAN_SELECT_ROW, ROOT, SP_EV_ROW, SP_MAX_EV_ROW, SP_REQ_START, SP_WIN_ROW,
                    genbutsu_from_obs, load_libriichi, opp_open_count_from_obs, opp_riichi_from_obs, read, save)
from predict import load_predictor
from reader import estimate_opponent_losses
from mjselfplay.evaluate import make_engine

OUT = ROOT / 'explanation/runs/v13_ladder'
BLACK = 'models/baselines/danny_bestpoint/model_bestpoint_danny.pth'
RIVAL = 'models/baselines/mortal_community/mortal_582500.pth'
READERS = {k: f'explanation/runs/fix_4080/ai_models/{k}.pt' for k in ('L0', 'L1')}
KEY = 0x76313361
ORIGIN = dict(record=700_000_000, play=710_000_000)
WALLS = 25                      # walls per block, four seat rotations each
SP_TENPAI_ROW = SP_WIN_ROW - 17

GROUPS = dict(
    attack=['ev', 'fb_outs'],
    basic=['risk0'],
    reading=['risk1'],
    price_hand=['r_turn', 'r_tenpai', 'r_iishanten', 'r_riichi', 'r_ownvalue'],
    price_score=['r_first', 'r_last', 'r_final', 'r_final_first', 'r_final_last',
                 'ev_first', 'ev_last', 'ev_final', 'ev_final_first', 'ev_final_last'],
    speed=['win', 'win_turn', 'tenpai', 'keep', 'outs'],
    tile=[f'{t}_{p}' for p in ('early', 'later') for t in ('guest', 'yakuhai', 'terminal', 'edge', 'dora', 'aka')]
         + ['kept_safe'])
NAMES = [n for g in GROUPS.values() for n in g]
COL = {n: i for i, n in enumerate(NAMES)}
PRICE, CRAFT = ['price_hand', 'price_score'], ['speed', 'tile']
RULES = {
    'attack': ['attack'],
    'basic': ['attack', 'basic'],
    'reading': ['attack', 'reading'],
    'reading+price': ['attack', 'reading'] + PRICE,
    'reading+craft': ['attack', 'reading'] + CRAFT,
    'reading+both': ['attack', 'reading'] + PRICE + CRAFT}
# Agreement only, never seated.
EXTRA = {
    'reading+price_hand': ['attack', 'reading', 'price_hand'],
    'reading+price_score': ['attack', 'reading', 'price_score'],
    'reading+speed': ['attack', 'reading', 'speed'],
    'reading+tile': ['attack', 'reading', 'tile'],
    'basic+both': ['attack', 'basic'] + PRICE + CRAFT,
    'attack+craft': ['attack'] + CRAFT}
ARMS = list(RULES) + ['black']
CTX = ['turn', 'shanten', 'rank', 'round', 'riichi', 'open2', 'fallback', 'declared']


def columns(groups):
    return [COL[n] for g in groups for n in GROUPS[g]]


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def next_dora(t):
    if t < 27:
        return t // 9 * 9 + (t % 9 + 1) % 9
    if t < 31:
        return 27 + (t - 27 + 1) % 4
    return 31 + (t - 31 + 1) % 3


DORA = np.zeros((34, 34), 'f')
for _t in range(34):
    DORA[_t, next_dora(_t)] = 1


def features(o, legal, ron):
    """o [n,1012,34], legal [n,37], ron {level: [n,3,34]} -> x [n,37,K], ctx [n,8]."""
    n = len(o)
    ev = (o[:, SP_EV_ROW] * o[:, SP_MAX_EV_ROW, :1] * 100000.)[:, BASE]
    ev = np.where(legal, ev, 0)
    win = o[:, SP_WIN_ROW][:, BASE]
    ten = o[:, SP_TENPAI_ROW][:, BASE]
    outs = o[:, SP_REQ_START:SP_REQ_START + 34].sum(2)[:, BASE] / 10
    keep = o[:, 875][:, BASE]
    fb = (ev.max(1) <= 0)[:, None]
    loss = estimate_opponent_losses(o)
    safe = genbutsu_from_obs(o)
    # A tile an opponent has discarded cannot be won on by that opponent. Every reader is told this.
    r0, r1 = [((ron[k] * ~safe) * loss[:, :, None]).sum(1)[:, BASE] / 1000 for k in ('L0', 'L1')]
    left = np.rint(o[:, 717, 0] * 69)
    turn = np.clip((69 - left) / 4, 0, 18)
    sh = o[:, 862:869, 0].argmax(1)
    rank = o[:, 15:19, 0].argmax(1)
    rnd = np.rint(o[:, 27, 0] * 7)
    final = rnd >= 7
    rii = opp_riichi_from_obs(o)
    op = opp_open_count_from_obs(o)
    f = np.zeros((n, 37, len(NAMES)), 'f')

    def put(name, v):
        f[:, :, COL[name]] = v
    e = ev / 1000
    put('ev', e)
    put('fb_outs', outs * fb)
    put('risk0', r0)
    put('risk1', r1)
    c = lambda v: np.asarray(v, 'f')[:, None]
    put('r_turn', r1 * c(turn / 18))
    put('r_tenpai', r1 * c(sh == 0))
    put('r_iishanten', r1 * c(sh == 1))
    put('r_riichi', r1 * c(rii.any(1)))
    put('r_ownvalue', r1 * c(np.clip(e.max(1), 0, 8)))
    for tag, w in dict(first=rank == 0, last=rank == 3, final=final, final_first=final & (rank == 0),
                       final_last=final & (rank == 3)).items():
        put('r_' + tag, r1 * c(w))
        put('ev_' + tag, e * c(w))
    put('win', win)
    put('win_turn', win * c(turn / 18))
    put('tenpai', ten)
    put('keep', keep)
    put('outs', outs * ~fb)
    ids = np.arange(34)
    wind = np.maximum(o[:, 25], o[:, 26]) > .5
    yaku = wind | (ids >= 31)[None]
    guest = (ids >= 27)[None] & ~yaku
    num = ids % 9
    term = np.broadcast_to((ids < 27) & ((num == 0) | (num == 8)), (n, 34))
    edge = np.broadcast_to((ids < 27) & ((num == 1) | (num == 7)), (n, 34))
    dora = o[:, 28:32].sum(1) @ DORA
    aka = np.broadcast_to(np.arange(37) >= 34, (n, 37))
    for p, w in dict(early=turn <= 6, later=turn > 6).items():
        for tag, v in dict(guest=guest, yakuhai=yaku, terminal=term, edge=edge, dora=dora).items():
            put(f'{tag}_{p}', v[:, BASE] * c(w))
        put(f'aka_{p}', aka * c(w))
    put('kept_safe', safe.sum(1)[:, BASE] * c(~rii.any(1)))
    f *= legal[:, :, None]
    ctx = np.stack([turn, sh, rank, rnd, rii.sum(1), (op >= 2).sum(1), fb[:, 0], o[:, 878, 0]], 1).astype('f')
    return f, ctx


class Seat:
    """The black box with an optional replacement for its discards."""
    engine_type = 'mortal'
    version = 4
    is_oracle = False
    gpu_sp = False
    enable_quick_eval = True
    enable_rule_based_agari_guard = False

    def __init__(self, black, readers, device):
        self.black, self.readers, self.device, self.name = black, readers, device, 'focal'
        self.reset(None, False)

    def reset(self, weights, keep):
        self.w, self.keep = weights, keep
        self.rows, self.n, self.same = [], 0, 0

    @torch.inference_mode()
    def risk(self, o, levels):
        x = torch.as_tensor(o, device=self.device, dtype=torch.float32)
        return {k: (self.readers[k].predict_probs(x)['ron'].cpu().numpy() if k in levels
                    else np.zeros((len(o), 3, 34), 'f')) for k in self.readers}

    def react_batch(self, obs, masks, inv):
        a, q, m, g = self.black.react_batch(obs, masks, inv)
        if self.w is None and not self.keep:
            return a, q, m, g
        mk = np.stack(masks)
        act = np.asarray(a)
        kan = np.array([x[KAN_SELECT_ROW, 0] > .5 for x in obs])
        ids = np.flatnonzero((act < 37) & ~kan & (mk[:, :37].sum(1) >= 2))
        if len(ids):
            o = np.stack([obs[i] for i in ids]).astype('f')
            legal = mk[ids, :37]
            used = lambda *gs: self.w[columns(gs)].any()
            need = ('L0', 'L1') if self.keep else [l for l, hit in (('L0', used('basic')), ('L1', used('reading', *PRICE))) if hit]
            f, ctx = features(o, legal, self.risk(o, need))
            if self.keep:
                self.rows.append((f, legal, act[ids].astype(np.int8), ctx))
            if self.w is not None:
                s = f.astype('d') @ self.w - 1e-7 * np.arange(37)
                new = np.where(legal, s, -np.inf).argmax(1)
                self.n += len(ids)
                self.same += int((BASE[new] == BASE[act[ids]]).sum())
                a = list(a)
                for i, v in zip(ids, new):
                    a[i] = int(v)
        return a, q, m, g


def setup(gpu):
    torch.set_num_threads(1)
    dev = torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(dev)
    black = make_engine(f'mortal:{ROOT / BLACK}', dev, 'black')
    rival = make_engine(f'mortal:{ROOT / RIVAL}', dev, 'rival')
    readers = {k: load_predictor(ROOT / p, dev)[0] for k, p in READERS.items()}
    return Seat(black, readers, dev), rival


def config(kind):
    import subprocess
    return dict(kind=kind, script=digest(__file__), native=digest(load_libriichi().__file__), key=KEY, origin=ORIGIN[kind],
                walls_per_block=WALLS, black=[BLACK, digest(ROOT / BLACK)], rival=[RIVAL, digest(ROOT / RIVAL)],
                readers={k: [p, digest(ROOT / p)] for k, p in READERS.items()}, features=NAMES, context=CTX,
                weights=digest(OUT / 'fit.json') if kind == 'play' else None, torch=torch.__version__,
                seat='focal seat i in rotation i, three copies of the rival')


def block(table, seat, rival, start):
    seats = [[0 if s == r else 1 for s in range(4)] for _ in range(WALLS) for r in range(4)]
    seeds = [(start + w, KEY) for w in range(WALLS) for _ in range(4)]
    raw = table.play_with_stats([seat, rival], seats, seeds)
    assert len(raw) == 4 * WALLS and all(sorted(r[1]) == [0, 1, 2, 3] for r in raw)
    return [dict(wall=start + i // 4, rot=i % 4, score=int(r[0][i % 4]), rank=int(r[1][i % 4]) + 1, hands=int(r[2]),
                 stats=[int(x) for x in r[4][i % 4]]) for i, r in enumerate(raw)]


def check_config(kind):
    path = OUT / f'{kind}_config.json'
    c = json.loads(json.dumps(config(kind)))
    if path.exists():
        assert read(path) == c, 'different code or inputs; use a new run folder'
    else:
        save(path, c)


def record(args):
    check_config('record')
    seat, rival = setup(args.gpu)
    table = load_libriichi().arena.Table()
    for b in range(args.lo, args.hi):
        dst = OUT / 'record' / f'{b:04d}.npz'
        if dst.exists():
            continue
        t = time.time()
        seat.reset(None, True)
        res = block(table, seat, rival, ORIGIN['record'] + b * WALLS)
        write_rows(dst, seat.rows, res)
        print(time.ctime(), 'record', b, round(time.time() - t, 1), 's', sum(len(r[0]) for r in seat.rows), 'choices', flush=True)


def write_rows(dst, rows, res):
    f, legal, act, ctx = [np.concatenate(z) for z in zip(*rows)]
    order = np.argsort(~legal, axis=1, kind='stable')[:, :14]          # at most 14 distinct discards
    assert legal.sum(1).max() <= 14
    i = np.arange(len(f))[:, None]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.part')
    with tmp.open('wb') as fp:
        np.savez(fp, x=f[i, order].astype('f'), legal=legal[i, order], tile=order.astype(np.int8), act=act, ctx=ctx,
                 match=json.dumps(res))
    tmp.replace(dst)


def load_rows(files):
    parts = [np.load(p) for p in files]
    d = {k: np.concatenate([z[k] for z in parts]) for k in ('x', 'legal', 'tile', 'act', 'ctx')}
    d['block'] = np.repeat(np.arange(len(parts)), [len(z['act']) for z in parts])
    return d


def fit_one(x, legal, y, cols, dev, l2=1e-6):
    x = torch.as_tensor(x[:, :, cols], device=dev, dtype=torch.float64)
    lg = torch.as_tensor(legal, device=dev)
    y = torch.as_tensor(y, device=dev, dtype=torch.long)
    sd = torch.stack([x[:, :, k][lg].std() for k in range(len(cols))]).clamp_min(1e-9)
    w = torch.zeros(len(cols), device=dev, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=300, history_size=20, line_search_fn='strong_wolfe', tolerance_grad=1e-9)

    def closure():
        opt.zero_grad()
        s = ((x / sd) @ w).masked_fill(~lg, -torch.inf)
        loss = torch.nn.functional.cross_entropy(s, y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    assert torch.isfinite(w).all()
    return (w / sd).detach().cpu().numpy(), float(w.grad.abs().max())


def fit(args):
    files = sorted((OUT / 'record').glob('*.npz'))
    assert files
    d = load_rows(files)
    y = (d['tile'] == d['act'][:, None]).argmax(1)
    assert (d['tile'][np.arange(len(y)), y] == d['act']).all() and d['legal'][np.arange(len(y)), y].all()
    assert np.isfinite(d['x']).all()
    dev = f'cuda:{args.gpu}'
    out = dict(blocks=[p.name for p in files], choices=len(y), features=NAMES, rules={})
    for name, groups in {**RULES, **EXTRA}.items():
        cols = columns(groups)
        w, grad = fit_one(d['x'], d['legal'], y, cols, dev)
        full = np.zeros(len(NAMES))
        full[cols] = w
        out['rules'][name] = dict(groups=groups, weights=full.tolist(), grad=grad)
        s = np.where(d['legal'], d['x'].astype('d') @ full - 1e-7 * d['tile'], -np.inf)
        top = BASE[d['tile'][np.arange(len(y)), s.argmax(1)]] == BASE[d['act']]
        print(f'{name:22s} train agreement {top.mean():.4f}  grad {grad:.1e}  ev {full[0]:.3f} risk {full[COL["risk0"]] + full[COL["risk1"]]:.3f}', flush=True)
    save(OUT / 'fit.json', out)


def play(args):
    check_config('play')
    seat, rival = setup(args.gpu)
    table = load_libriichi().arena.Table()
    fitted = read(OUT / 'fit.json')
    assert fitted['features'] == NAMES
    for b in range(args.lo, args.hi):
        for arm in ARMS:
            dst = OUT / 'play' / f'{b:04d}_{arm}.json'
            if dst.exists():
                continue
            t = time.time()
            black = arm == 'black'
            seat.reset(None if black else np.array(fitted['rules'][arm]['weights']), black)
            res = block(table, seat, rival, ORIGIN['play'] + b * WALLS)
            if black:
                write_rows(OUT / 'test' / f'{b:04d}.npz', seat.rows, res)
            save(dst, dict(arm=arm, block=b, seconds=time.time() - t, choices=seat.n, same=seat.same, matches=res))
        print(time.ctime(), 'block', b, 'done', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['record', 'fit', 'play'])
    p.add_argument('--lo', type=int, default=0)
    p.add_argument('--hi', type=int, default=0)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--out', default='')
    a = p.parse_args()
    if a.out:
        OUT = ROOT / 'explanation/runs' / a.out
    globals()[a.mode](a)
