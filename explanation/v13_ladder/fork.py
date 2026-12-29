"""One position, two tiles, two ways to go on. When does the black box's choice start to pay?

    python fork.py run LO HI GPU [OUT] [WALLS]
    python fork.py report [OUT]

The black box plays fresh logged matches. Wherever its discard differs from the rule (attack value and full
reading), up to PICKS positions per match are drawn at random. Each is replayed with either tile on the same
reshuffled walls and finished to the end of the hand by the black box or by the rule. In both cases calls,
riichi and wins come from the black box, as in the first round. Opponents keep their real hands.
"""
import gzip, json, shutil, sys, time
import importlib.util
from pathlib import Path
import numpy as np
import torch
# Built from the repository's training/libriichi, which can stop a continuation after a few turns.
NATIVE = Path(__file__).resolve().parent / 'native/libriichi.so'
if NATIVE.exists():
    _s = importlib.util.spec_from_file_location('libriichi', NATIVE)
    sys.modules['libriichi'] = importlib.util.module_from_spec(_s); _s.loader.exec_module(sys.modules['libriichi'])
import ladder as L
from ladder import BASE, COL, KEY, NAMES, OUT, digest, features, load_libriichi, read, save, setup
from common import TILES, SP_MAX_EV_ROW, stable

ORIGIN, PICKS, SEEDS, TURNS = 720_000_000, 8, 4, (1, 2, 4, 6, 9)
TIE_EV, TIE_RISK = 10, 20
ID = {t: i for i, t in enumerate(TILES)}


def decisions(path, seat):
    """Own discards outside riichi: hand lines, prefix end, tile, observation."""
    lines = gzip.open(path, 'rt', encoding='utf-8').read().splitlines()
    state, hand, out, declared = load_libriichi().state.PlayerState(seat), [], [], False
    for k, line in enumerate(lines):
        e = json.loads(line)
        if e['type'] == 'start_kyoku':
            hand, declared = [], False
        if e['type'] == 'reach' and e['actor'] == seat:
            declared = True
        if e['type'] == 'dahai' and e['actor'] == seat and not declared:
            o, m = state.encode_obs(4, False)
            if m[:37].sum() >= 2:
                out.append((list(hand), ID[e['pai']], np.asarray(o, 'f'), np.asarray(m)))
        state.update(line)
        hand.append(line)
    return out


def run(lo, hi, gpu, out='fork', walls=25):
    dst = OUT / out
    dst.mkdir(exist_ok=True)
    cfg = json.loads(json.dumps(dict(script=digest(__file__), native=digest(NATIVE), ladder=digest(L.__file__), first=read(OUT / 'play_config.json'), origin=ORIGIN,
                                     picks=PICKS, seeds=SEEDS, turns=TURNS, walls=walls, tie=[TIE_EV, TIE_RISK])))
    if (dst / 'config.json').exists(): assert read(dst / 'config.json') == cfg, 'different code or inputs'
    else: save(dst / 'config.json', cfg)
    base, rival = setup(gpu)
    strong, rule = L.Seat(base.black, base.readers, base.device), L.Seat(base.black, base.readers, base.device)
    w = np.array(read(OUT / 'fit.json')['rules']['reading']['weights'])
    strong.reset(None, False); rule.reset(w, False)
    arena = load_libriichi().arena
    for b in range(lo, hi):
        if (dst / f'{b:04d}.npz').exists(): continue
        t0 = time.time()
        logs = dst / f'logs_{b:04d}'
        shutil.rmtree(logs, ignore_errors=True); logs.mkdir()
        games = [(ORIGIN + b * walls + v, r) for v in range(walls) for r in range(4)]
        names = [f'{s}_{r}' for s, r in games]
        arena.Table(log_dir=str(logs)).play([strong, rival], [[0 if s == r else 1 for s in range(4)] for _, r in games], [(s, KEY) for s, _ in games], names)
        t1 = time.time()
        rows, hands, pos, total = [], [], [], 0
        for (wall, r), name in zip(games, names):
            f = next(logs.glob(name + '*'))
            d = decisions(f, r)
            o, legal, act = np.stack([x[2] for x in d]), np.stack([x[3] for x in d]), np.array([x[1] for x in d])
            a, q, _, _ = base.black.react_batch(list(o), list(legal), None)
            assert (np.asarray(a) == act).all(), 'replayed position gives another move'
            total += len(d)
            x, ctx = features(o, legal[:, :37], base.risk(o, ('L1',)))
            s = np.where(legal[:, :37], x.astype('d') @ w - 1e-7 * np.arange(37), -np.inf)
            pick = s.argmax(1)
            diff = np.flatnonzero(BASE[pick] != BASE[act])
            rng = np.random.default_rng(stable('fork', wall, r))
            for i in sorted(rng.choice(diff, min(PICKS, len(diff)), False)) if len(diff) else []:
                g = lambda n: 1000 * float(x[i, act[i], COL[n]] - x[i, pick[i], COL[n]])
                hands.append(d[i][0]); pos.append((len(hands) - 1, len(d[i][0]) - 1, r))
                k0 = json.loads(d[i][0][0])
                rows.append([wall, r, len(d), len(diff), act[i], pick[i], g('ev'), g('risk1'), float(q[i][act[i]] - q[i][pick[i]]), *ctx[i],
                             'ESWN'.index(k0['bakaze']) * 4 + k0['kyoku'] - 1, k0['honba'], k0['kyotaku'], *k0['scores'],
                             1000 * float(np.where(legal[i, :37], x[i, :, COL['ev']], 0).max())])
        t2 = time.time()
        cache = arena.KyokuSim.prepare_prefixes(hands, pos)
        assert all(cache.valid_flags()), [e for e in cache.errors() if e][:3]
        rows = np.array(rows, 'd'); n = len(rows)
        eng, sim = [strong, rule, rival], arena.KyokuSim()

        def go(turns, seeds):
            jobs, at = [], []
            for i in range(n):
                seat = int(rows[i, 1])
                for v in seeds:
                    for t in (0, 1):                                    # 0 black box's tile, 1 the rule's
                        for c in (0, 1):                                # 0 black box goes on, 1 the rule goes on
                            jobs.append((i, int(rows[i, 4 + t]), stable('fork', int(rows[i, 0]), seat, i, v), [c if s == seat else 2 for s in range(4)], turns))
            return jobs, sim.run_truncated(cache, jobs, eng, 3200)
        jobs, res = go(0, range(SEEDS))
        end = res['outcomes']
        assert all(o['ok'] for o in end), [o['error'] for o in end if not o['ok']][:3]
        score = np.array([o['scores'] for o in end], np.int32).reshape(n, SEEDS, 2, 2, 4)
        flags = np.array([[o['kyotaku_left'], o['has_hora'], o['can_renchan'], o['has_abortive_ryukyoku'], o['turns']] for o in end], np.int16).reshape(n, SEEDS, 2, 2, 5)
        t3 = time.time()
        # the first wall again, looked at after a few turns: still going, attack value, shanten, calls, riichi
        curve = np.full((n, len(TURNS), 2, 2, 5), np.nan, 'f')
        for j, k in enumerate(TURNS):
            jobs, res = go(k, (0,))
            oc = res['outcomes']; assert all(o['ok'] for o in oc)
            v = np.full((len(jobs), 5), np.nan, 'f'); v[:, 0] = [o['truncated'] for o in oc]
            o, at = res['leaf_obs'], res['leaf_job_idx']
            v[at, 1] = o[:, SP_MAX_EV_ROW, 0].astype('f') * 100000
            v[at, 2] = o[:, 862:869, 0].argmax(1)
            v[at, 3] = np.stack([(o[:, 751 + m * 5:755 + m * 5] > .5).any((1, 2)) for m in range(4)], 1).sum(1)
            v[at, 4] = o[:, 878, 0]
            curve[:, j] = v.reshape(n, 2, 2, 5)
            done = v[:, 0] == 0
            assert (np.array([x['scores'] for x in oc]).reshape(n, 2, 2, 4)[done.reshape(n, 2, 2)] == score[:, 0][done.reshape(n, 2, 2)]).all(), 'the same wall ended differently'
        tmp = dst / f'{b:04d}.part'
        with tmp.open('wb') as fp:
            np.savez_compressed(fp, rows=rows, score=score, flags=flags, curve=curve, total=total,
                                cols=['wall', 'seat', 'decisions', 'differing', 'black', 'rule', 'd_ev', 'd_risk', 'loss', *L.CTX, 'kyoku', 'honba', 'kyotaku', 's0', 's1', 's2', 's3', 'best_ev'],
                                prefix=np.array(['\n'.join(h) for h in hands]))
        tmp.replace(dst / f'{b:04d}.npz')
        shutil.rmtree(logs)
        print(time.ctime(), 'block', b, 'positions', n, 'differ %.3f' % (rows[:, 3].sum() / PICKS / max(total, 1)), 'games %.0f replay %.0f ends %.0f curve %.0f s' % (t1 - t0, t2 - t1, t3 - t2, time.time() - t3), flush=True)


def report(out='fork'):
    fs = sorted((OUT / out).glob('[0-9]*.npz')); z = [np.load(p) for p in fs]
    R, S, C = [np.concatenate([a[k] for a in z]) for k in ('rows', 'score', 'curve')]
    col = {k: j for j, k in enumerate(z[0]['cols'])}; c = lambda k: R[:, col[k]]
    seat = c('seat').astype(int); n = len(R)
    start = R[:, [col[f's{k}'] for k in range(4)]][np.arange(n), seat]
    mine = np.take_along_axis(S, seat[:, None, None, None, None], 4)[..., 0] - start[:, None, None, None]     # n seed tile cont
    weight = c('differing') / np.minimum(c('differing'), PICKS)
    _, wall = np.unique(c('wall'), return_inverse=True); W = wall.max() + 1
    g = np.random.default_rng(13); boot = np.stack([np.bincount(g.integers(0, W, W), minlength=W) for _ in range(4000)])
    def mean(v, m):
        v, m = np.where(m, v, 0) * weight, m * weight
        a, b = np.bincount(wall, v, W), np.bincount(wall, m, W)
        r = (boot @ a) / (boot @ b)
        return [round(float(a.sum() / b.sum()), 2), *np.round(np.percentile(r, [2.5, 97.5]), 2).tolist()]
    adv = (mine[:, :, 0] - mine[:, :, 1]).mean(1)              # n continuation
    tie = (abs(c('d_ev')) < TIE_EV) & (abs(c('d_risk')) < TIE_RISK)
    threat = (c('riichi') > 0) | (c('open2') > 0)
    res = dict(files=len(fs), positions=n, tie_share=mean(tie * 1., np.ones(n, bool)), tie_loss_share=float((c('loss') * weight * tie).sum() / (c('loss') * weight).sum()))
    for tag, m in dict(all=np.ones(n, bool), tie=tie, other=~tie, quiet=~threat, threat=threat).items():
        res[tag] = dict(n=int(m.sum()), black_goes_on=mean(adv[:, 0], m), rule_goes_on=mean(adv[:, 1], m), difference=mean(adv[:, 0] - adv[:, 1], m))
    end = mine[:, 0]
    for tag, m in dict(all=np.ones(n, bool), tie=tie).items():
        for t, name in enumerate(('black_goes_on', 'rule_goes_on')):
            for j, k in enumerate(TURNS):
                on = C[:, j, :, t, 0] > 0
                bank = np.where(on, 0, end[:, :, t]); ev = np.where(on, np.nan_to_num(C[:, j, :, t, 1]), 0)
                f = lambda v: mean(v[:, 0] - v[:, 1], m)
                res[f'{tag} {name} turn {k}'] = dict(points_banked=f(bank), attack_value_alive=f(ev), both=f(bank + ev), going=f(on * 100.),
                                                     tenpai_or_won=f(100. * np.where(on, C[:, j, :, t, 2] <= 0, end[:, :, t] > 0)))
    save(OUT / f'{out}_report.json', res)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    m, *a = sys.argv[1:]
    if m == 'run': run(*map(int, a[:3]), *a[3:4], **(dict(walls=int(a[4])) if len(a) > 4 else {}))
    else: report(*a)
