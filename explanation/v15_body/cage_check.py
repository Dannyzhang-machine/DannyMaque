"""独立核对 cage.py：把抽中顶点的打法存成策略表，用原来的正向评估器重算四家平均顺位。"""
from cage import *
worst = 0; cnt = 0
for name in ("race3", "race3_target", "race4_dealin"):
    g = Race(R4[name]); ref, _, _ = spe(g); D = np.load(H / f"results/cage_{name}.npz"); V, W = D["V"], D["W"]; n, S = g.n, g.S; half = (n - 1) / 2; act = ref.argmax(-1); U = (n + 1) / 2 - g.Urank * half
    for i in np.random.default_rng(1).choice(len(V), 8, replace=False):
        z = np.zeros(n)
        for d in range(n):
            goal = sum(W[i, k] * U[:, (d + k) % n] for k in range(n)); e = torch.as_tensor(np.r_[goal, goal], device=g.dev)[None, :, None].clone(); T = torch.zeros((g.T, S), dtype=torch.int8, device=g.dev)
            for t in range(g.T - 1, -1, -1):
                s = t % n; q = torch.stack(g._step_values(e, s), 2)[0, :, :, 0]; r = g.relidx_t[s]; a = act[g.T - t - 1][r]
                if s == d: a = torch.where(torch.gather(q, 1, a[:, None])[:, 0] >= q.max(-1).values - 1e-12 * abs(W[i]).sum(), a, q.argmax(-1)); T[g.T - t - 1][r] = a.to(torch.int8)
                e[0, :S, 0] = torch.gather(q, 1, a[:, None])[:, 0]
            u = g.evaluate(torch.stack([ref.float(), g.onehot(T).float()]), [[int(s == d) for s in range(n)]])[0]; z += ((n + 1) / 2 - u * half)[[(d + k) % n for k in range(n)]] / n
        worst = max(worst, abs(z - V[i, :n]).max()); cnt += 1
print("vertices", cnt, "max diff", worst)
