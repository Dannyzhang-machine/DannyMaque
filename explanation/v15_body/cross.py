"""麻将里要用的量法，先在有精确答案的小游戏上检验。
基准打法 π 固定。桌 j = 三家同一种风格 θ_j。每个决策点把所有合法动作各走一步、之后按 π 打，得到这一桌的逐手最好选择 L_j。
local(i,j)  坐在桌 i，用 L_i 而不用 L_j 的好处，按 π 走到的局面相加。麻将能直接测。
real(i,j)   精确答案：桌 i 的最优应对比桌 j 的最优应对在桌 i 上多赢多少，即针对性的真实价值。
π 取均衡 E（练好了）和 θ=1.5 的均衡 P（没练到位）两种。单位：名次。"""
import sys, json, time, dataclasses; from cage import *; from sweep import groups
TH = [0., -3., -1.5, 1.5, 3.]
@torch.no_grad()
def run(name, ru):
    g = Race(ru); n, S = g.n, g.S; half = (n - 1) / 2; bank = torch.stack([spe(Race(dataclasses.replace(ru, theta=t)))[0] for t in TH]); act = bank.argmax(-1); m = len(TH); out = {}
    _, BRv, BRa = g.focal_q(bank, np.repeat(np.arange(m)[:, None], n - 1, 1), batch=5, want_q=False); ar = torch.arange(S, device=g.dev); f64 = dict(device=g.dev, dtype=torch.float64)
    for lab, b in (("E", 0), ("P", 3)):
        L = torch.empty((m, g.T, S), dtype=torch.long, device=g.dev)
        for j in range(m):                                                      # 逐手最好选择；打平时保留 π 的动作
            for d in range(n):
                ext = torch.as_tensor(g.Urank[:, d], **f64).repeat(2)[None, :, None].clone()
                for t in range(g.T - 1, -1, -1):
                    s = t % n; q = torch.stack(g._step_values(ext, s), 2)[0, :, :, 0]; r = g.relidx_t[s]; tau = g.T - t - 1
                    if s == d: a = act[b][tau][r].long(); L[j, tau, r] = torch.where(q[ar, a] >= q.max(1).values - 1e-9, a, q.argmax(1))
                    else: a = act[j][tau][r].long()
                    ext[0, :S, 0] = q[ar, a]
        real = np.zeros((m, m)); loc = np.zeros((m, m)); base = np.zeros(m)
        for i in range(m):
            for d in range(n):
                ext = torch.zeros((1, 2 * S, 1 + 2 * m), **f64); ext[0, :, :1 + m] = torch.as_tensor(g.Urank[:, d], **f64).repeat(2)[:, None]
                for t in range(g.T - 1, -1, -1):
                    s = t % n; q = torch.stack(g._step_values(ext, s), 2)[0]; r = g.relidx_t[s]; tau = g.T - t - 1
                    if s == d:
                        a = act[b][tau][r].long(); new = torch.empty((S, 1 + 2 * m), **f64); new[:, 0] = q[ar, a, 0]
                        for j in range(m): new[:, 1 + j] = q[ar, BRa[j, tau, r].long(), 1 + j]; new[:, 1 + m + j] = q[ar, L[j, tau, r], 0] - q[ar, a, 0] + q[ar, a, 1 + m + j]
                    else: new = q[ar, act[i][tau][r].long()]
                    ext[0, :S] = new
                e = ext[0, g.start].cpu().numpy() * half / n; base[i] += e[0]; real[i] += e[1:1 + m]; loc[i] += e[1 + m:]
        R = np.diag(real)[:, None] - real; Lc = np.diag(loc)[:, None] - loc; assert R.min() > -1e-6 and Lc.min() > -1e-9 and abs(np.diag(real) - BRv * half).max() < 1e-5
        o = ~np.eye(m, dtype=bool); out[lab] = dict(real=R[o].mean(), local=Lc[o].mean(), real_max=R.max(), local_max=Lc.max(), step=np.diag(loc).mean(), gain=(np.diag(real) - base).mean(), home_real=(R[1, 4] + R[4, 1]) / 2, home_local=(Lc[1, 4] + Lc[4, 1]) / 2)
    return out
if __name__ == "__main__":
    k, m = map(int, sys.argv[1:3]); D = H / "results/cross"; D.mkdir(parents=True, exist_ok=True); ALL = {a: v for gr in groups().values() for a, v in gr.items()}
    for x in (sys.argv[3:] or sorted(ALL)[k::m]):
        if (D / f"{x}.json").exists(): continue
        t0 = time.time(); r = run(x, ALL[x]); json.dump(r, open(D / f"{x}.json", "w")); print(x, f"{time.time()-t0:.0f}s", {a: {b: round(float(c), 4) for b, c in v.items()} for a, v in r.items()}, flush=True)
