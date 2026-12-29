"""小游戏里，换对手后动作的好坏还一不一致，与麻将 signal_v2 同一口径，精确计算。
自己用 θ=0 的打法，三家对手同为 θ=−3、0、+3 之一。每个局面把每个动作走一步，减去本局面平均，按局面出现的概率加权。
eps：对手只走出一部分，(1−eps)·θ0 的打法 + eps·θ 的打法，检验“麻将里几种对手其实很像”。
保留 = 对着一种对手量出的动作差距，换到另一种对手面前剩多少（麻将 0.980）。相关是两两相关的平均（麻将 0.979）。
差异 = 两种对手（−3 与 +3）在同一局面下动作概率的平均差（全变差）。
python agree_small.py 第几个 共几个，写 agree/*.json"""
import json, sys, time; from pathlib import Path; import numpy as np, torch
sys.path.insert(0, '.'); from prepare_boxes import B, KINDS, P, TH, Hidden
H = Path(__file__).resolve().parent; (H / 'agree').mkdir(exist_ok=True); EPS = (.1, .25, .5, 1.); ID = [TH.index(-3.), TH.index(0.), TH.index(3.)]
@torch.no_grad()
def cell(kind, p):
    view, rule = KINDS[kind]; s = Hidden(rule(p) if p else B, view); bank, ex = s.equilibria(TH); n = s.n; res = []; z = TH.index(0.)
    for eps in EPS:
        opp = torch.stack([(1 - eps) * bank[z] + eps * bank[i] for i in ID]); C = np.zeros((3, 3)); W = tv = 0.
        for s0 in range(n):
            pol = lambda t: (bank[z][None].expand(3, -1, -1, -1) if t % n == s0 else opp)[:, s.T - t - 1][:, s.info[t % n]]; occ = s.forward(pol); e = s.ext(s.U[None].expand(3, -1, -1))
            for t in range(s.T - 1, -1, -1):
                q = torch.stack(s.g._step_values(e, t % n), 2); w = occ[t].mean(0)
                if t % n == s0: v = q[..., s0] * 1.5; v = v - v.mean(-1, keepdim=True); C += torch.einsum('s,isa,jsa->ij', w, v, v).cpu().numpy() / v.shape[-1]; W += float(w.sum())
                else: a = pol(t); tv += float((w * (a[0] - a[2]).abs().sum(-1)).sum()) / 2
                e[:, :s.S] = (q * pol(t)[..., None]).sum(2)
        d = np.diag(C); ij = [(0, 1), (0, 2), (1, 2)]; cor = [C[i, j] / np.sqrt(d[i] * d[j]) for i, j in ij]; res.append(dict(eps=eps, cor=float(np.mean(cor)), keep=float((C.sum() - d.sum()) / 2 / d.sum()), size=float(np.sqrt(d.mean() / W)), change=float(np.mean([np.sqrt(max(d[i] + d[j] - 2 * C[i, j], 0) / W) for i, j in ij])), tv=tv / (W * (n - 1))))
    return res, float(ex.max())
todo = [(k, p) for p in (.5, .3, .7, 1., 0, .6, .4, .8) for k in ('seen', 'passive', 'hidden', 'flag')] if len(sys.argv) < 4 else [(sys.argv[3], float(x)) for x in sys.argv[4].split(',')]
for kind, p in todo[int(sys.argv[1])::int(sys.argv[2])]:
    f = H / f'agree/{kind}_{p:g}.json'; t0 = time.time()
    if not f.exists(): r, ex = cell(kind, p); json.dump(dict(kind=kind, p=p, ex=ex, r=r), open(f, 'w')); print(kind, p, *[f"eps{x['eps']} 相关{x['cor']:.3f} 保留{x['keep']:.3f} 差异{x['tv']:.1%}" for x in r], f'{time.time() - t0:.0f}s', flush=True)
