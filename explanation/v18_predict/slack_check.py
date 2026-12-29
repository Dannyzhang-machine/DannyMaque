"""每个局面的余地（对手只用不怎么亏的动作）和能造成的影响（任何动作），哪个更能指出需要看人的局面。我固定坐 0 号位。"""
import sys, torch, numpy as np; sys.stdout.reconfigure(encoding='utf-8'); sys.path[:0] = ['explanation/v17_nonlinear', 'explanation/v15_body']
import dataclasses; from run import groups; from game import Race2, TH, equilibrium
al = {a: r for g in groups().values() for a, r in g.items()}; EPS = float(sys.argv[1]) if len(sys.argv) > 1 else .01
def wcorr(x, y, w):
    r = lambda v: np.interp(v, np.unique(v), (lambda c, k: (np.cumsum(c) - c / 2))(np.bincount(np.unique(v, return_inverse=True)[1], w), 0)); a, b = r(np.round(x, 9)), r(np.round(y, 9)); a = a - w @ a / w.sum(); b = b - w @ b / w.sum(); d = (w @ (a * a) * (w @ (b * b)))**.5; return w @ (a * b) / d if d > 1e-12 else np.nan
res = []
for nm in ('any_p0.5', 'any_p0.6', 'any_p0.7', 'safe0.3_p0.4', 'cost1_p0.8', 'leader_p0.7', 'n3_p0.6'):
    ru = al[nm]; g = Race2(ru); n = g.n; h = (n - 1) / 2; st = [equilibrium(Race2(dataclasses.replace(ru, theta=t))).long() for t in TH]; occ = g.occupancy(g.onehot(st[0])[None], np.zeros((1, n), int))[0].double()
    ext = torch.as_tensor(g.Urank, device=g.dev, dtype=torch.float64).repeat(2, 1)[None].repeat(10, 1, 1); live = torch.as_tensor(~(g.P == g.N).any(1), device=g.dev); C = []; W = []; tot = np.zeros(4)
    for t in range(g.T - 1, -1, -1):
        s = t % n; q = torch.stack(g._step_values(ext, s), 2); a = torch.stack([st[0][g.T - t - 1, g.relidx_t[s]]] * 10)
        if s == 0:
            v = q[1:6, ..., 0] * h; ch = v[:, None] - v[None]; dep = (ch.max(-1).values - ch.min(-1).values).flatten(0, 1).max(0).values
            pr = [((q[i, ..., 0] - q[j, ..., 0]) * h).max(-1).values for i, j in ((6, 7), (8, 9))]; w = torch.where(live, occ[t], 0.); m = w > 1e-7
            if m.sum() > 30: X = [z[m].cpu().numpy() for z in (dep, *pr, w)]; C.append([wcorr(X[1], X[0], X[3]), wcorr(X[2], X[0], X[3])]); W.append(X[3].sum()); tot += [X[3] @ X[0], X[3] @ X[1], X[3] @ X[2], X[3].sum()]
        else:
            for j in range(5): a[1 + j] = st[j][g.T - t - 1, g.relidx_t[s]]
            own = q[0, ..., s] * h; good = own >= own.max(-1, keepdim=True).values - EPS
            a[6] = torch.where(good, q[6, ..., 0], -9.).argmax(-1); a[7] = torch.where(good, q[7, ..., 0], 9.).argmin(-1); a[8] = q[8, ..., 0].argmax(-1); a[9] = q[9, ..., 0].argmin(-1)
        ext[:, :g.S] = torch.gather(q, 2, a[:, :, None, None].expand(10, g.S, 1, n))[:, :, 0]
    C, W = np.array(C), np.array(W); k = np.isfinite(C).all(1); c = (C[k] * W[k, None]).sum(0) / W[k].sum(); res.append(c)
    print(f"{nm:13s} 与看人程度的相关：余地 {c[0]:+.2f}，能造成的影响 {c[1]:+.2f} | 平均 看人 {tot[0]/tot[3]:.3f} 余地 {tot[1]/tot[3]:.3f} 影响 {tot[2]/tot[3]:.3f}", flush=True)
r = np.array(res); print('ε', EPS, '全部为正', bool((r[:, 0] > 0).all()), '余地中位', r[:, 0].round(2).tolist(), round(float(np.median(r[:, 0])), 2), '余地高于影响的规则数', int((r[:, 0] > r[:, 1]).sum()), '/ 7，影响中位', round(float(np.median(r[:, 1])), 2))
