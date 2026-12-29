"""天然坐标：n 家平均顺位之和恒定，所以一局的期望结果就是 n-1 维里的一个点。
任何打法都出不了名次排列的凸包（两人是线段，三人是六边形，四人是截角八面体）。
其余各家照精确均衡打，一家任意打（从最强到故意输），能到的全部点组成一个凸体；这里倒推出它的顶点。
输出每个顶点的 (自己, 下家, 对家, 上家) 平均顺位和自己的头尾率变化，按座位平均。"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "v11_rules"))
from race import Race, Rules
from spe import spe
def risk(g):                                                              # 拿第一或末位的比例，并列平分
    P, n = g.P, g.n; u = np.zeros(n); u[0] = u[-1] = 1.; c = np.r_[0, np.cumsum(u)]; o = np.zeros(P.shape)
    for i in range(n): gt = (P > P[:, [i]]).sum(1); eq = (P == P[:, [i]]).sum(1); o[:, i] = (c[gt + eq] - c[gt]) / eq
    return o if n > 2 else 0 * o
Q = [torch.float64]
def directions(n, m=24):
    lam = np.r_[-np.geomspace(1e3, 1e-2, 14), 0., np.geomspace(1e-2, 1e3, 22)]                      # 正：自己想赢；负：自己想输
    if n == 2: return np.array([[1., 0], [-1, 0]])
    B = np.linalg.svd(np.ones((1, n - 1)))[2][1:]                                                       # 对手之间怎么分的平面
    A = np.array([[-1.], [1.]]) if n == 3 else np.c_[np.cos(np.arange(m) * 2 * np.pi / m), np.sin(np.arange(m) * 2 * np.pi / m)]
    return np.array([np.r_[-l, a @ B] for a in A for l in lam])                                          # 最大化 w·(各家顺位)
@torch.no_grad()
def cage(g, ref, W, batch=480):
    n, S = g.n, g.S; act = ref.argmax(-1); half = (n - 1) / 2; f = Q[0]
    base = torch.cat([torch.as_tensor((n + 1) / 2 - g.Urank * half, device=g.dev, dtype=f)], 1); rx = risk(g); out = []
    for i in range(0, len(W), batch):
        w0 = torch.as_tensor(W[i:i + batch], device=g.dev, dtype=f); L = len(w0); acc = torch.zeros((L, n + 1), device=g.dev, dtype=f)
        for d in range(n):
            b = torch.cat([base, torch.as_tensor(rx[:, d:d + 1], device=g.dev, dtype=f)], 1); rel = [(d + k) % n for k in range(n)]
            w = torch.zeros((L, n + 1), device=g.dev, dtype=f); w[:, rel] = w0
            ext = b.repeat(2, 1)[None].expand(L, 2 * S, n + 1).clone()
            for t in range(g.T - 1, -1, -1):
                s = t % n; q = torch.stack(g._step_values(ext, s), 2); a = act[g.T - t - 1][g.relidx_t[s]][None].expand(L, S)
                if s == d:
                    sc = torch.einsum("lsac,lc->lsa", q, w); m = sc.max(-1).values
                    a = torch.where(torch.gather(sc, 2, a[:, :, None])[..., 0] >= m - 1e-12 * w.abs().sum(1)[:, None], a, sc.argmax(-1))
                ext[:, :S] = torch.gather(q, 2, a[:, :, None, None].expand(L, S, 1, n + 1))[:, :, 0]
            r = ext[:, g.start]; acc += torch.cat([r[:, rel], r[:, n:]], 1) / n
        out.append(acc.cpu().numpy())
    return np.vstack(out)
R4 = {"race2": Rules(n=2, D=2), "race3": Rules(n=3), "race3_target": Rules(n=3, D=2), "race4": Rules(), "race4_dealin": Rules(qd=1., g=2), "race4_target": Rules(D=1)}
if __name__ == "__main__":
    for name in sys.argv[1:] or R4:
        t0 = time.time(); g = Race(R4[name]); ref, _, k = spe(g); assert k is not None; n = g.n
        W = directions(n); V = cage(g, ref, W); np.savez(H / f"results/cage_{name}.npz", V=V, W=W)
        assert abs(V[:, :n].sum(1) - n * (n + 1) / 2).max() < 1e-9
        o = V[:, 0]; print(name, f"{time.time()-t0:.0f}s own {o.min():.3f}..{o.max():.3f}", end=" | ")
        if n > 2:
            sp = V[:, 1:n].max(1) - V[:, 1:n].min(1); i = sp.argmax(); print("max spread among others", sp[i].round(3), "at own", o[i].round(3), V[i].round(2), end="")
        print(flush=True); del g; torch.cuda.empty_cache()
