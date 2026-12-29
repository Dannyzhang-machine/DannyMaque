"""严格部分：对五种风格和五桌上的我，打一下最早在多大得手率开始划算；低于它时 V、best 是否与不能打人时相同。
宽松部分：θ=0 全员新均衡时，沿途与旧均衡不同的决策有几次，只按改变次数算的上界（名次）有多大。这个上界太松，对应的定理已删。"""
import sys, dataclasses, torch, numpy as np; sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, 'explanation/v18_predict'); sys.path[:0] = ['explanation/v17_nonlinear', 'explanation/v15_body']
from run import groups; from game import Race2, TH, equilibrium; rep = dataclasses.replace; al = {a: r for g in groups().values() for a, r in g.items()}; D = 'explanation/v17_nonlinear/results/'
def early(ru, th, opp=None):
    """opp=None：全员同一均衡；否则三家照 opp 打，我按旧世界最优应对。返回（所有局面最早划算的 p，动作表）。"""
    g0, g1 = Race2(rep(ru, ph=0., theta=th)), Race2(rep(ru, ph=1., theta=th)); g = g1; n = g.n; low = 9.; ended = torch.as_tensor((g.P == g.N).any(1), device=g.dev); act = torch.zeros((g.T, g.S), dtype=torch.long, device=g.dev)
    for me in ([None] if opp is None else range(n)):
        ext = torch.as_tensor(g.Urank, device=g.dev, dtype=torch.float64).repeat(2, 1)[None].clone()
        for t in range(g.T - 1, -1, -1):
            s = t % n; a1 = torch.stack(g1._step_values(ext, s), 2)[0]; own = a1[:, :2, s]; a = (own >= own.max(1, keepdim=True).values - 1e-12).to(torch.int8).argmax(1)
            if me is not None and s != me: a = opp[g.T - t - 1, g.relidx_t[s]]
            else:
                a0 = torch.stack(g0._step_values(ext, s), 2)[0]; b = a0[:, 2:, s] - own.max(1).values[:, None]; k = a1[:, 2:, s] - a0[:, 2:, s]; r = torch.where((k > 1e-9) & ~ended[:, None], -b / k.clamp(min=1e-12), 9.); low = min(low, float(r.min()))
                if me is None: act[g.T - t - 1, g.relidx_t[s]] = a
            ext[0, :g.S] = torch.gather(a1, 1, a[:, None, None].expand(g.S, 1, n))[:, 0]
    return low, act
for tag, no in (('any', 'base'), ('safe0.3', 'safe0.3_none'), ('safe0.7', 'safe0.7_none'), ('D2', 'base'), ('cost1', 'base'), ('leader', 'base'), ('n3', 'n3_none')):
    ru = al[tag + '_p0.5']; e = [early(ru, t) for t in TH]; mine = [early(ru, 0., a)[0] for _, a in e]; low = min([x for x, _ in e] + mine); z0 = np.load(D + no + '.npz'); out = []
    for nm in sorted((k for k in al if k.startswith(tag + '_p')), key=lambda k: al[k].ph)[:4]: z = np.load(D + nm + '.npz'); out.append(f"p={al[nm].ph:g}:{max(abs(z['V'] - z0['V']).max(), abs(z['best'] - z0['best']).max()) * (ru.n - 1) / 2:.1e}")
    print(tag, '最早划算的 p 五种风格', np.round([x for x, _ in e], 3), '五桌的我', np.round(mine, 3), '| 与不能打人时最大相差', out, flush=True)
old = early(al['any_p0.5'], 0.)[1]
for p in (0.2, 0.3, 0.4, 0.5, 0.55, 0.6): g = Race2(al[f'any_p{p:g}']); a = equilibrium(g).long(); o = g.occupancy(g.onehot(a)[None], np.zeros((1, 4), int))[0].double(); c = sum(float((o[t] * (a[g.T - t - 1, g.relidx_t[t % 4]] != old[g.T - t - 1, g.relidx_t[t % 4]])).sum()) for t in range(g.T)); print(f'得手率 {p}: 每场改变 {c:.3f} 次选择，只按次数的上界约 {1.5 * 2 * 2 * c:.2f} 名')
