"""定理 Price.distance 用的 L：在精确均衡下，行动者改走别的动作，别人最多亏多少 / 自己亏多少。
只看均衡会走到的局面。另算"几乎免费害人"的机会：自己亏不到 0.001 名、却让某一家亏 0.05 名以上的决策占比。"""
import sys, torch, numpy as np; sys.stdout.reconfigure(encoding='utf-8'); sys.path[:0] = ['explanation/v17_nonlinear', 'explanation/v15_body']
from run import groups; from game import Race2, equilibrium
import json; R = json.load(open('explanation/v18_predict/games_ifg.json')); al = {a: r for g in groups().values() for a, r in g.items()}
print('规则 | L 最大 | 决策中 L>1 的占比 | 免费害人占比 | 主动打人更划算的占比 | G 距离')
for nm in sys.argv[1:]:
    ru = al[nm]; g = Race2(ru); n = g.n; h = (n - 1) / 2; act = equilibrium(g); occ = g.occupancy(g.onehot(act)[None], np.zeros((1, n), int))[0]
    ext = torch.as_tensor(g.Urank, device=g.dev, dtype=torch.float64).repeat(2, 1)[None].clone(); Lm = 0; tot = big = free = hit = 0.
    for t in range(g.T - 1, -1, -1):
        s = t % n; q = torch.stack(g._step_values(ext, s), 2)[0] * h; a = act[g.T - t - 1, g.relidx_t[s]].long()
        e = torch.gather(q, 1, a[:, None, None].expand(g.S, 1, n)); d = e - q; own = d[..., s].clamp(min=0); o = [j for j in range(n) if j != s]; vic = d[..., o].max(-1).values
        w = occ[t].double(); live = w > 1e-7; r = torch.where(vic > 1e-9, vic / own.clamp(min=1e-12), 0 * vic).max(1).values
        if live.any(): Lm = max(Lm, float(r[live].max()))
        tot += float(w[live].sum()); big += float(w[live & (r > 1)].sum()); free += float(w[live & ((own < 1e-3) & (vic > .05)).any(1)].sum()); hit += float(w[live & (a >= 2)].sum())
        ext[0, :g.S] = e[:, 0] / h
    print(f"{nm:14s} | {'无穷(超过1e6)' if Lm > 1e6 else round(Lm, 1)} | {big/tot:.1%} | {free/tot:.2%} | {hit/tot:.1%} | {R[nm]['G']:.3f} {R[nm]['dist']:.3f}", flush=True)
