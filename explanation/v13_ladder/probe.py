"""Replay the black box on test walls (same games as its arm) and keep its candidate scores and other strong models' picks.

    python probe.py LO HI GPU
"""
import sys, time
import numpy as np
import torch
import ladder as L
from ladder import BASE, KAN_SELECT_ROW, KEY, ORIGIN, OUT, ROOT, WALLS, features, load_libriichi, make_engine, read, save, setup, block

PEERS = {'M-DQN': 'mortal:' + L.RIVAL, 'S42': 'mortal:models/baselines/mortal_s42/s42-inference.pth',
         'M-298k': 'mortal:models/baselines/mortal_298k/mortal_298k.pth', 'pi0': 'policy:models/policy/pi0_bc_20261016.pt',
         'pi_sym': 'policy:models/policy/rl_it240_20261124.pt'}


class Probe(L.Seat):
    def react_batch(self, obs, masks, inv):
        a, q, m, g = self.black.react_batch(obs, masks, inv)
        mk, act = np.stack(masks), np.asarray(a)
        kan = np.array([x[KAN_SELECT_ROW, 0] > .5 for x in obs])
        ids = np.flatnonzero((act < 37) & ~kan & (mk[:, :37].sum(1) >= 2))
        if len(ids):
            o = np.stack([obs[i] for i in ids]).astype('f')
            only = mk[ids].copy()
            only[:, 37:] = False                                   # peers are asked for a discard only
            peers = np.stack([np.asarray(e.react_batch(list(o), list(only), None)[0]) for e in self.peers], 1)
            f, ctx = features(o, only[:, :37], self.risk(o, ('L0', 'L1')))
            self.rows.append((f, only[:, :37], act[ids].astype(np.int8), ctx, np.asarray(q, 'f')[ids, :37], peers.astype(np.int8),
                              o[:, :4].sum(1).astype(np.int8), (o[:, 723:751].reshape(-1, 4, 7, 34)[:, :, :4].sum(2)).astype(np.int8),
                              o[:, 28:32].sum(1).astype(np.int8)))
        return a, q, m, g


if __name__ == '__main__':
    lo, hi, gpu = map(int, sys.argv[1:])
    seat, rival = setup(gpu)
    dev = seat.device
    seat = Probe(seat.black, seat.readers, dev)
    seat.peers = [make_engine(s.split(':')[0] + ':' + str(ROOT / s.split(':')[1]), dev, n) for n, s in PEERS.items()]
    table = load_libriichi().arena.Table()
    (OUT / 'probe').mkdir(exist_ok=True)
    for b in range(lo, hi):
        dst = OUT / 'probe' / f'{b:04d}.npz'
        if dst.exists():
            continue
        t = time.time()
        seat.reset(None, True)
        res = block(table, seat, rival, ORIGIN['play'] + b * WALLS)
        ref = OUT / 'play' / f'{b:04d}_black.json'
        same = read(ref)['matches'] == res if ref.exists() else None
        assert same is not False, 'replay differs from the black arm'
        x, legal, act, ctx, q, peers, hand, river, dora = [np.concatenate(z) for z in zip(*seat.rows)]
        order = np.argsort(~legal, 1, kind='stable')[:, :14]
        i = np.arange(len(x))[:, None]
        tmp = dst.with_suffix('.part')
        with tmp.open('wb') as fp:
            np.savez(fp, x=x[i, order], legal=legal[i, order], tile=order.astype(np.int8), act=act, ctx=ctx, q=q[i, order], peers=peers,
                     hand=hand, river=river, dora=dora, names=list(PEERS))
        tmp.replace(dst)
        print(time.ctime(), 'probe', b, len(act), 'same games', same, round(time.time() - t, 1), 's', flush=True)
