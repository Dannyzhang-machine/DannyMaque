"""小游戏里同一个量，精确计算。自己用五种认真打的打法之一，三家对手同为五种之一，只改一手，按局面出现的概率加权。
看不见进度时，自己平时只看得到自己的进度，但这里挑动作按真实局面挑，与麻将的续打一致（麻将也用真实手牌）。
python price_small.py 规则 ... ，写 small/*.npz"""
import sys, time; from pathlib import Path; import numpy as np, torch
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1] / 'paper/figures/partE')); from prepare_boxes import B, KINDS, P, TH, Hidden
LAM = np.array([0, .1, .25, .5, 1, 2, 4, 1e6]); (H / 'small').mkdir(exist_ok=True)
@torch.no_grad()
def cell(kind, p):
    view, rule = KINDS[kind]; s = Hidden(rule(p) if p else B, view); bank, ex = s.equilibria(TH); n = s.n; OUT = np.zeros((5, 5, len(LAM), 3)); cnt = 0
    for i in range(5):
        for s0 in range(n):
            tab = torch.arange(5, device=s.dev); pol = lambda t: (bank[i][None].expand(5, -1, -1, -1) if t % n == s0 else bank[tab])[:, s.T - t - 1][:, s.info[t % n]]; occ = s.forward(pol); e = s.ext(s.U[None].expand(5, -1, -1)); vi = [(s0 + d) % n for d in range(1, n)]
            for t in range(s.T - 1, -1, -1):
                q = torch.stack(s.g._step_values(e, t % n), 2)
                if t % n == s0:
                    r = q * -1.5; own = -r[..., s0]; o = r[..., vi]; side = (o - o.mean(-1, keepdim=True)) * 1.5; z0 = own.argmax(-1, keepdim=True); g0, h0 = own.gather(2, z0), side.gather(2, z0[..., None].expand(-1, -1, 1, 3))[:, :, 0]
                    for l, L in enumerate(LAM):
                        x = own[..., None] * (1 if L <= 1 else 1 / L if L < 1e5 else 1e-9) + side * min(L, 1); a = x.argmax(2) if L else z0.expand(-1, -1, 3); c = g0 - own.gather(2, a); h = side.gather(2, a[:, :, None])[:, :, 0] - h0; w = occ[t][..., None]; OUT[i, :, l] += (torch.stack([(c * w).sum((1, 2)), (h * w).sum((1, 2)), ((a != z0) * w).sum((1, 2))], -1) / 3).cpu().numpy()
                    cnt += float(occ[t].sum(1).mean())
                e[:, :s.S] = (q * pol(t)[..., None]).sum(2)
    return OUT / (cnt / 5), float(ex.max())
import os; PS = [float(x) for x in os.environ['PS'].split(',')] if 'PS' in os.environ else P
for kind in sys.argv[1:]:
    for p in PS:
        t0 = time.time(); x, ex = cell(kind, p); m = x.mean((0, 1)); np.savez(H / f'small/{kind}_{p:g}.npz', x=x, lam=LAM, ex=ex); r = m[1:, 0] / np.maximum(m[1:, 1], 1e-12); print(kind, p, '害到(千分之一名)', (m[1:, 1] * 1e3).round(1), '每害1名自己付', r.round(2), f'{time.time() - t0:.0f}s', flush=True)
