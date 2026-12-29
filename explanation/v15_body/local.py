"""不靠搜索的量法能不能量出针对的好处。固定打法 E，桌 τ。每个决策点把所有合法动作各走一步、之后仍按 E 打，得到优势 A(s,a)=Q(s,a)−Q(s,E)。
real  知道同桌是谁时精确多赢多少（最优应对）。
step  按 E 实际走到的局面，把每一步可改善的量 max_a A 加起来（麻将里能直接测的量）。
upper 按最优应对走到的局面加起来：由性能差分引理必有 real ≤ upper。
同时核对引理本身：最优应对局面上 Σ A(s,最优应对动作) 应等于 real。单位：名次。"""
import sys, json, itertools, dataclasses, time; from cage import *; TH = [0., -3., -1.5, 1.5, 3.]
@torch.no_grad()
def run(name, ru, m=24):
    g = Race(ru); n, S = g.n, g.S; half = (n - 1) / 2; bank = torch.stack([spe(Race(dataclasses.replace(ru, theta=t)))[0] for t in TH]); act = bank.argmax(-1); T = np.array(list(itertools.product(range(5), repeat=n - 1))); T = T[np.random.default_rng(0).permutation(len(T))[:m]]
    _, BR, Best = g.focal_q(bank, T, batch=8, want_q=False); res = []
    for i, tb in enumerate(T):
        acc = np.zeros(4)
        for d in range(n):
            u = torch.as_tensor(g.Urank[:, d], device=g.dev, dtype=torch.float64); ext = torch.zeros((1, 2 * S, 5), device=g.dev, dtype=torch.float64); ext[0, :, 0] = u.repeat(2); ext[0, :, 1] = u.repeat(2)   # V_E, V_BR, step, upper, lemma
            for t in range(g.T - 1, -1, -1):
                s = t % n; q = torch.stack(g._step_values(ext, s), 2)[0]; r = g.relidx_t[s]; tau = g.T - t - 1; ar = torch.arange(S, device=g.dev)
                if s == d:
                    a = act[0][tau][r].long(); b = Best[i][tau][r].long(); A = q[:, :, 0] - q[ar, a, 0][:, None]; mx = A.max(1).values
                    new = torch.stack([q[ar, a, 0], q[ar, b, 1], mx + q[ar, a, 2], mx + q[ar, b, 3], A[ar, b] + q[ar, b, 4]], 1)
                else: new = q[ar, act[tb[(s - d) % n - 1]][tau][r].long()]
                ext[0, :S] = new
            e = ext[0, g.start].cpu().numpy(); acc += np.array([e[1] - e[0], e[2], e[3], e[4]]) / n
        res.append(acc * half)
    R = np.array(res); assert abs(R[:, 0] - R[:, 3]).max() < 1e-6 and (R[:, 0] <= R[:, 2] + 1e-9).all()
    print(f"{name:14s} 桌{len(R)} real {R[:,0].mean():.4f} step {R[:,1].mean():.4f} upper {R[:,2].mean():.4f} | step/real {R[:,1].mean()/R[:,0].mean():.2f} 逐桌相关 {np.corrcoef(R[:,0],R[:,1])[0,1]:.2f}", flush=True); np.save(H / f"results/local_{name}.npy", R)
if __name__ == "__main__":
    from sweep import groups; ALL = {k: v for gr in groups().values() for k, v in gr.items()}; ALL.update(R4)
    for x in sys.argv[1:]: run(x, ALL[x])
