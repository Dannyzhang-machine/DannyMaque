"""独立核对：把顶点对应的打法存成策略表，用原来的正向评估器 Race.evaluate 重算 Z、X、Y。X 用另一套计分的 Race 评估。"""
import numpy as np, torch, body as B
from body import *
def tables(g, ref, k, f, l):                      # 单个方向，各座位一张表
    n, S = g.n, g.S; act = ref.argmax(-1); half = (n - 1) / 2; out = []
    U = -g.Urank * half; X = risk(g)
    for d in range(n):
        v = (d + k) % n; oth = [o for o in range(n) if o != d]; Y = U[:, v] - sum(U[:, o] for o in oth if o != v) / (n - 2)
        # sum of others excluding victim / (n-2)
        goal = np.cos(f) * X[:, d] / SX + np.sin(f) * Y / SY - l * U[:, d] / .1
        e = torch.as_tensor(np.r_[goal, goal], device=g.dev)[None, :, None].clone(); T = torch.zeros((g.T, S), dtype=torch.int8, device=g.dev)
        for t in range(g.T - 1, -1, -1):
            s = t % n; q = torch.stack(g._step_values(e, s), 2)[0, :, :, 0]; r = g.relidx_t[s]; a = act[g.T - t - 1][r]
            if s == d: b = q.argmax(-1); a = torch.where(torch.gather(q, 1, a[:, None])[:, 0] >= q.max(-1).values - 1e-12, a, b); T[g.T - t - 1][r] = a.to(torch.int8)
            e[0, :S, 0] = torch.gather(q, 1, a[:, None])[:, 0]
        out.append(T)
    return out
worst = 0
for name in ("race3", "race3_target"):
    g = Race(RULES[name]); ref, _, _ = spe(g); D = json.load(open(H / f"results/{name}.json")); V = np.array(D["V"])[1:]; n = g.n; half = (n - 1) / 2
    g2 = Race(RULES[name]); xr = np.concatenate([risk(g2)]); g2.Urank_t = torch.as_tensor(xr, dtype=torch.float32, device=g.dev)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(V), 14, replace=False):
        k, f, l = D["J"][i]; tb = tables(g, ref, int(k), f, l); bank = torch.cat([ref[None].float()] + [g.onehot(x)[None].float() for x in tb]); z = np.zeros(3)
        seats = [[0] * n] + [[d + 1 if s == d else 0 for s in range(n)] for d in range(n)]
        u = -g.evaluate(bank, seats) * half; x = g2.evaluate(bank, seats)
        for d in range(n):
            v = (d + int(k)) % n; du = u[d + 1] - u[0]; o = [q for q in range(n) if q not in (d, v)]; z += np.array([du[d], x[d + 1, d] - x[0, d], du[v] - du[o].mean()]) / n
        worst = max(worst, abs(z - V[i]).max())
print("max |reverse - forward| over 28 vertices:", worst)
