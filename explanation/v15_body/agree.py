"""小游戏里算同一个量，精确值，作麻将的参照。终点模型坐一席，三家同为 L-3 / L0 / L+3，自己之后仍按原打法，逐处比较各动作的价值。
只看概率不低于 .05 的前三个动作，减候选平均，按三种桌上实际到达的频率加权。corr 与 direct.py 同式，没有噪声。"""
import sys, json, time; from arrow import *
@torch.no_grad()
def agree(ru, ths=tuple(range(-3, 4))):
    g = Race(ru); n, S, A, T_ = g.n, g.S, g.A, g.T; pol = lines(g, ru, ths).float(); pol /= pol.sum(-1, keepdim=True); opp = [ths.index(t) for t in (-3, 0, 3)]; out = []; half = (n - 1) / 2; U = torch.as_tensor(g.Urank, device=g.dev, dtype=torch.float64) * half
    for b in range(len(ths)):
        Q = torch.zeros((3, T_, S, A), dtype=torch.float64, device=g.dev); w = torch.zeros((T_, S), dtype=torch.float64, device=g.dev)
        for o in range(3):
            for d in range(n):
                ext = U[:, d].repeat(2)[None, :, None].clone(); occ = g.occupancy(pol, [[b if s == d else opp[o] for s in range(n)]])[0]
                for t in range(T_ - 1, -1, -1):
                    s = t % n; q = torch.stack(g._step_values(ext, s), 2)[0, :, :, 0]; r = g.relidx_t[s]; tau = T_ - t - 1
                    if s == d: Q[o, tau, r] = q; w[tau, r] += occ[t].double() / (3 * n)
                    ext[0, :S, 0] = (q * pol[b if s == d else opp[o], tau, r]).sum(1)
        p = pol[b]; top = p.topk(min(3, A), -1); c = torch.zeros_like(p, dtype=torch.bool).scatter_(-1, top.indices, True) & (p >= .05); k = c.sum(-1); Q = torch.where(c, Q, 0); Q = torch.where(c, Q - Q.sum(-1, keepdim=True) / k.clamp(min=1)[..., None], 0); W = w * (k > 1) / k.clamp(min=1); X = torch.einsum("ots a,pts a,ts->op".replace(" ", ""), Q, Q, W).cpu().numpy(); e = np.sqrt(np.diag(X)); C = X / np.outer(e, e); N = float((w * (k > 1)).sum())
        out.append(dict(theta=ths[b], far=float(C[0, 2]), near=float((C[0, 1] + C[1, 2]) / 2), size=float((np.trace(X) / 3 / N) ** .5), change=float((max(X[0, 0] + X[2, 2] - 2 * X[0, 2], 0) / N) ** .5), n=N))
    return out
if __name__ == "__main__":
    ALL = {a: v for gr in groups().values() for a, v in gr.items()}; harm = json.load(open(H.parent / "v11_rules/results/harm.json")); O = H / "results/agree"; O.mkdir(parents=True, exist_ok=True); k, m = map(int, sys.argv[1:3])
    for x in [x for x in sorted(ALL) if ALL[x].n > 2][k::m]:
        if not (O / f"{x}.json").exists(): json.dump(agree(ALL[x]), open(O / f"{x}.json", "w")); torch.cuda.empty_cache()
