"""只用谁都不许打人的均衡，算打一下的好处，预测各组的拐点。打人的价值对得手率 p 是线性的，所以算 p=0 和 p=1 两次即可。"""
import sys, json, dataclasses, torch, numpy as np; sys.stdout.reconfigure(encoding='utf-8'); sys.path[:0] = ['explanation/v17_nonlinear', 'explanation/v15_body']
from run import groups; from game import Race2, TH
S = {r['rule']: r for r in json.load(open('explanation/v17_nonlinear/summary.json'))}; al = {a: r for g in groups().values() for a, r in g.items()}; P = np.linspace(0, 1, 201); rep = dataclasses.replace
def gain(ru, th=0.):
    g0, g1 = Race2(rep(ru, ph=0., theta=th)), Race2(rep(ru, ph=1., theta=th)); g = g1; n = g.n; h = (n - 1) / 2; ext = torch.as_tensor(g.Urank, device=g.dev, dtype=torch.float64).repeat(2, 1)[None].clone()
    act = torch.zeros((g.T, g.S), dtype=torch.long, device=g.dev); A = []
    for t in range(g.T - 1, -1, -1):
        s = t % n; a0 = torch.stack(g0._step_values(ext, s), 2)[0]; a1 = torch.stack(g1._step_values(ext, s), 2)[0]; own = a1[:, :2, s]
        a = (own >= own.max(1, keepdim=True).values - 1e-12).to(torch.int8).argmax(1); act[g.T - t - 1, g.relidx_t[s]] = a; v = own.max(1).values
        A.append((t, (a0[:, 2:, s] - v[:, None]) * h, (a1[:, 2:, s] - a0[:, 2:, s]) * h)); ext[0, :g.S] = torch.gather(a1, 1, a[:, None, None].expand(g.S, 1, n))[:, 0]
    occ = g.occupancy(g.onehot(act)[None], np.zeros((1, n), int))[0]; G = torch.zeros(len(P), dtype=torch.float64, device=g.dev); C = G.clone(); tot = 0; low = 9.; p = torch.as_tensor(P, device=g.dev)
    ended = torch.as_tensor((g.P == g.N).any(1), device=g.dev)
    for t, b, k in A:
        w = occ[t].double(); adv = (b[:, :, None] + k[:, :, None] * p).max(1).values; G += (w[:, None] * adv.clamp(min=0)).sum(0); C += (w[:, None] * (adv > 1e-9)).sum(0); tot += w.sum()
        ok = (k > 1e-12) & ~ended[:, None]; r = torch.where(ok, -b / k.clamp(min=1e-12), 9.); low = min(low, float(r.min()))
    return G.cpu().numpy(), (C / tot).cpu().numpy(), low
def cross(tag):
    r = sorted((v['ph'], v['dist']) for k, v in S.items() if k.startswith(tag + '_p')); x, y = map(np.array, zip(*r)); i = int(np.argmax(y >= .1)); return x[i-1] + (.1 - y[i-1]) / (y[i] - y[i-1]) * (x[i] - x[i-1])
tags = ['any', 'safe0.3', 'safe0.7', 'D2', 'cost1', 'leader', 'n3']; Q = {}; act = {t: cross(t) for t in tags}
for t in tags: ru = al[t + '_p0.5']; Q[t] = gain(ru); print(t, '真实拐点', round(act[t], 3), 'θ=0 最早划算的 p', round(Q[t][2], 3), '在拐点处 S', round(float(np.interp(act[t], P, Q[t][0])), 4), '占比', round(float(np.interp(act[t], P, Q[t][1])), 3), flush=True)
inv = lambda y, v: float(np.interp(v, y, P)) if v <= y[-1] else 1.
for nm, i in (('每场好处 S', 0), ('划算的决策占比', 1)):
    v = np.interp(act['any'], P, Q['any'][i]); e = {t: inv(Q[t][i], v) for t in tags[1:]}; er = [abs(e[t] - act[t]) for t in e]; print(nm, '定标', round(float(v), 4), {t: round(x, 3) for t, x in e.items()}, '平均误差', round(np.mean(er), 3), '最大', round(max(er), 3))
c = act['any'] / .5; r = {t: c * al[t + '_p0.5'].ps / al[t + '_p0.5'].D for t in tags[1:]}
for nm, e in (('一律 0.59', {t: act['any'] for t in r}), ('格数比固定', r)): er = [abs(e[t] - act[t]) for t in r]; print(nm, {t: round(x, 3) for t, x in e.items()}, '平均误差', round(np.mean(er), 3), '最大', round(max(er), 3))
