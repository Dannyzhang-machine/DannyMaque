"""Which decisive hands does each form change, at the forked riichi and quiet positions?  python forms_hands.py   (exploratory)"""
import contextlib, io
import numpy as np, torch
from forms import DST, FORMS, Form, score, COLS, join
with contextlib.redirect_stdout(io.StringIO()): from swaps_threat import paid, won, own, quiet, ri, w, c, black, rule
z = [np.load(DST / f'fork_{b:04d}.npz') for b in range(96)]; x, g, tile, k = [np.concatenate([a[n] for a in z]) for n in ('x', 'legal', 'tile', 'ctx')]; i = np.arange(len(x)); at = [((tile == v[:, None]) & g).argmax(1) for v in (black, rule)]; u, v = torch.as_tensor(join(x, k), device='cuda:0'), torch.as_tensor(g, device='cuda:0'); P = []
for f in FORMS:
    d = []
    for s in range(1 if f == 'sum' else 3):
        if f == 'sum': y = np.where(g, x[:, :, COLS].astype('d') @ np.load(DST / 'sum_w.npy'), -np.inf)
        else: n = Form(f, u.shape[2]).to('cuda:0'); n.load_state_dict(torch.load(DST / f'{f}_{s}.pt', weights_only=True)); y = score(n.eval(), u, v)
        d.append(y[i, at[0]] - y[i, at[1]])
    P.append(np.array(d))
P = [p for p in P] + [np.ones((1, len(x)))]; out = dict(turn=c('turn') + 1, quiet=quiet, riichi=ri, w=w, paid=paid[:, :, :, 1], won=won[:, :, :, 1], own=own[:, :, :, 1], d_risk=c('d_risk'), d_ev=c('d_ev'))
for n, p in zip((*FORMS, 'M-Deep'), P): out['p_' + n] = p.astype('f')
np.savez_compressed(DST / 'hands.npz', **out)
for m, q in (('riichi', ri), ('quiet', quiet)):
    for n, p in zip((*FORMS, 'M-Deep'), P):
        for e, h in (('deal', paid), ('win', won)): a, b = h[:, :, 0, 1], h[:, :, 1, 1]; r = [np.mean([((s > 0) & q)[:, None] * t for s in p], 0).sum() for t in (b & ~a, a & ~b)]; print(m, n, e, 'rule only %.0f  M-Deep only %.0f  net %.0f' % (*r, r[0] - r[1]), end=' | ')
        print()
