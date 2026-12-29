"""不挑最好的一手：换对手让动作价值改变多少，相对动作之间本来的差别。每个决策点各合法动作的价值先减去该点平均。
D_ij = 桌 i 与桌 j 上动作价值之差的平方，A_i = 桌 i 上动作价值的平方，都按桌 i 上 π 实际到达的局面、合法动作等权累加。ratio = sqrt(ΣD/ΣA)。
麻将里两者都能用两半牌山的乘积无偏估计。real 取自 cross.py 的精确答案。"""
import sys; sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 2)[0]); import sys, json, time, dataclasses; from cage import *; from sweep import groups; TH = [0., -3., -1.5, 1.5, 3.]
@torch.no_grad()
def run(name, ru):
    g = Race(ru); n, S = g.n, g.S; half = (n - 1) / 2; act = torch.stack([spe(Race(dataclasses.replace(ru, theta=t)))[0] for t in TH]).argmax(-1); m = len(TH); f64 = dict(device=g.dev, dtype=torch.float64); ar = torch.arange(S, device=g.dev); out = {}
    for lab, b in (("E", 0), ("P", 3)):
        Q = torch.zeros((m, g.T, S, g.A), **f64)
        for j in range(m):
            for d in range(n):
                ext = torch.as_tensor(g.Urank[:, d], **f64).repeat(2)[None, :, None].clone()
                for t in range(g.T - 1, -1, -1):
                    s = t % n; q = torch.stack(g._step_values(ext, s), 2)[0, :, :, 0]; r = g.relidx_t[s]; tau = g.T - t - 1
                    if s == d: Q[j, tau, r] = (q - q.mean(1, keepdim=True)) * half
                    ext[0, :S, 0] = q[ar, act[b if s == d else j][tau][r].long()]
        A2 = np.zeros(m); D2 = np.zeros((m, m)); cnt = np.zeros(m)
        for i in range(m):
            f = torch.cat([(Q[i] ** 2).mean(-1)[..., None], ((Q[i][None] - Q) ** 2).mean(-1).permute(1, 2, 0), torch.ones_like(Q[0, ..., :1])], -1)
            for d in range(n):
                ext = torch.zeros((1, 2 * S, m + 2), **f64)
                for t in range(g.T - 1, -1, -1):
                    s = t % n; q = torch.stack(g._step_values(ext, s), 2)[0]; r = g.relidx_t[s]; tau = g.T - t - 1; new = q[ar, act[b if s == d else i][tau][r].long()]
                    ext[0, :S] = new + f[tau][r] if s == d else new
                e = ext[0, g.start].cpu().numpy() / n; A2[i] += e[0]; D2[i] += e[1:1 + m]; cnt[i] += e[-1]
        o = ~np.eye(m, dtype=bool); h = [(1, 4), (4, 1)]
        out[lab] = dict(ratio=float((D2[o].sum() / (A2.sum() * (m - 1))) ** .5), ratio_home=float((sum(D2[x] for x in h) / (A2[1] + A2[4])) ** .5), rms_D=float((sum(D2[x] for x in h) / (cnt[1] + cnt[4])) ** .5), rms_A=float(((A2[1] + A2[4]) / (cnt[1] + cnt[4])) ** .5), total_D=float(sum(D2[x] for x in h) / 2), n=float(cnt.mean()))
    return out
if __name__ == "__main__":
    k, m = map(int, sys.argv[1:3]); D = H / "archive/results/ratio"; D.mkdir(parents=True, exist_ok=True); ALL = {a: v for gr in groups().values() for a, v in gr.items()}
    for x in (sys.argv[3:] or sorted(ALL)[k::m]):
        if not (D / f"{x}.json").exists(): json.dump(run(x, ALL[x]), open(D / f"{x}.json", "w")); print(x, flush=True)
