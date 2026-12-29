"""决策空间 = 一家在允许的代价内能造成的全部结果。其余各家照精确均衡打，只用规则倒推，不抽样、不训练、不拟合。
三个量都是终局结果的期望，单位与麻将相同：
  Z 自己的平均顺位变差多少    X 拿第一或末位的比例变化（冒险）    Y 指定一家比其他对手多变差多少（针对）
对每个方向 (cos f, sin f) 和价格 lam，行动者倒推最大化 cos f*X/sx + sin f*Y/sy - lam*Z，得到形状的一个顶点。
可行结果的集合是凸的（混合打法连成线段），顶点的凸包就是形状。"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1] / "v11_rules"))
from race import Race, Rules
from spe import spe
LAM = np.concatenate([[0.], np.geomspace(3e-2, 1e4, 27)]); PHI = np.arange(16) * np.pi / 8
SX, SY = .1, .1

def risk(g):
    P, n = g.P, g.n; u = np.zeros(n); u[0] = u[-1] = 1.; c = np.r_[0, np.cumsum(u)]; o = np.zeros(P.shape)
    for i in range(n): gt = (P > P[:, [i]]).sum(1); eq = (P == P[:, [i]]).sum(1); o[:, i] = (c[gt + eq] - c[gt]) / eq
    return o if n > 2 else 0 * o

@torch.no_grad()
def vertices(g, ref, keep=False):
    n, S = g.n, g.S; act = ref.argmax(-1); half = (n - 1) / 2                 # 分数 1..-1 换成顺位
    rk = torch.as_tensor(-g.Urank * half, device=g.dev, dtype=torch.float32); rx = torch.as_tensor(risk(g), device=g.dev, dtype=torch.float32)
    J = [(k, f, l) for k in range(1, n) for f in PHI for l in LAM]; L = len(J)
    ks, fs, ls = (torch.tensor([j[i] for j in J], device=g.dev, dtype=torch.float32) for i in range(3)); ks = ks.long()
    out = torch.zeros((L, 3), device=g.dev, dtype=torch.float32); tab = torch.zeros((L, g.T, S), dtype=torch.int8) if keep else None
    for d in range(n):
        base = torch.cat([rk, rx[:, d:d + 1]], 1); w = torch.zeros((L, n + 1), device=g.dev, dtype=torch.float32)       # 目标是终局量的线性组合
        W = torch.zeros((L, 3, n + 1), device=g.dev, dtype=torch.float32); W[:, 0, d] = 1; W[:, 1, n] = 1; v = (d + ks) % n
        if n > 2:
            for o in range(n):
                if o != d: W[:, 2, o] = -1. / (n - 2)
            W[torch.arange(L), 2, v] = 1.
        w = torch.cos(fs)[:, None] / SX * W[:, 1] + torch.sin(fs)[:, None] / SY * W[:, 2] - ls[:, None] * W[:, 0] / .1
        ext = base.repeat(2, 1)[None].expand(L + 1, 2 * S, n + 1).clone()
        for t in range(g.T - 1, -1, -1):
            s = t % n; q = torch.stack(g._step_values(ext, s), 2); a = act[g.T - t - 1][g.relidx_t[s]][None].expand(L + 1, S).clone()
            if s == d:
                sc = torch.einsum("lsac,lc->lsa", q[:L], w); m = sc.max(-1).values; same = torch.gather(sc, 2, a[:L, :, None])[..., 0] >= m - 2e-6*w.abs().sum(1)[:,None]
                a[:L] = torch.where(same, a[:L], sc.argmax(-1))                              # 打平时不动
            ext[:, :S] = torch.gather(q, 2, a[:, :, None, None].expand(L + 1, S, 1, n + 1))[:, :, 0]
        r = ext[:, g.start]; out += torch.einsum("lac,lc->la", W, r[:L] - r[L:]) / n
    return out.cpu().numpy(), J

RULES = {"race2": Rules(n=2, D=2), "race4": Rules(), "race4_dealin": Rules(qd=1., g=2), "race4_target": Rules(D=1), "race3": Rules(n=3), "race3_target": Rules(n=3, D=2)}
if __name__ == "__main__":
    (H / "results").mkdir(exist_ok=True)
    for name in sys.argv[1:] or RULES:
        t0 = time.time(); g = Race(RULES[name]); ref, _, k = spe(g); assert k is not None
        V, J = vertices(g, ref); V = np.vstack([np.zeros(3), V])
        assert V[:, 0].min() > -1e-6, V[:, 0].min()                                        # 均衡处谁也不能单方面变强
        json.dump(dict(rule=g.ru.tag(), V=V.tolist(), J=J), open(H / f"results/{name}.json", "w"))
        from scipy.spatial import ConvexHull
        def lim(col, sgn, h):                                                               # 代价不超过 h 时的上限：凹包络
            z, y = V[:, 0], sgn * V[:, col]; b = max(y[z <= h], default=0.)
            i, j = np.nonzero((z[:, None] <= h) & (z[None] > h)); return max(b, (y[i] + (y[j] - y[i]) * (h - z[i]) / (z[j] - z[i])).max() if len(i) else 0.)
        print(name, f"{time.time()-t0:.0f}s", "| 代价(名次):冒险−/+ 百分点, 针对 名次 |", " ; ".join(f"{h:g}: -{100*lim(1,-1,h):.1f}/+{100*lim(1,1,h):.1f}, {lim(2,1,h):.3f}" for h in (1e-6, .01, .03, .06, .1)), flush=True)
        del g; torch.cuda.empty_cache()
