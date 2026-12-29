"""核对 harm.py：导出损人打法的策略表，用 race.evaluate（float32，独立路径）实打；并汇总。"""
import json, numpy as np, torch
from race import Race
from spe import spe
from sweep import groups
from harm import at
R = {k: v for gr in groups().values() for k, v in gr.items()}
for name in ("n3D2", "D2c0", "leaderD1c1", "theta+0", "n2D2"):
    g = Race(R[name]); ref, _, _ = spe(g); n, S = g.n, g.S; act = ref.argmax(-1)
    for k in range(1, n):
        tab = torch.zeros((g.T, S), dtype=torch.long, device=g.dev); U = torch.as_tensor(g.Urank, device=g.dev, dtype=torch.float64)
        for d in range(n):
            ext = U.repeat(1, 2, 1).reshape(1, 2 * S, n).clone(); v = (d + k) % n
            for t in range(g.T - 1, -1, -1):
                s = t % n; q = torch.stack(g._step_values(ext, s), 2); a = act[g.T - t - 1][g.relidx_t[s]]
                if s == d:
                    a = (1e5 * q[0, ..., d] - q[0, ..., v]).argmax(-1); tab[g.T - t - 1][g.relidx_t[s]] = a
                ext[0, :S] = torch.gather(q[0], 1, a[:, None, None].expand(S, 1, n))[:, 0]
        bank = torch.stack([ref, g.onehot(tab).float()])
        seats = np.zeros((n + 1, n), int); seats[np.arange(n), np.arange(n)] = 1
        u = g.evaluate(bank, seats); ds = np.arange(n)
        print(f"{name:11s} victim +{k}: own loss {np.mean(u[n, ds]-u[ds, ds]):+.1e}  victim loss {np.mean(u[n, (ds+k)%n]-u[ds, (ds+k)%n]):+.4f}")
    del g; torch.cuda.empty_cache()
d = json.load(open("results/harm.json")); print(len(d))
for c in ("n2", "no", "multi"):
    for h in (1e-6, 1e-2):
        x = sorted((at(np.array(r["own"]), np.array(r["vic"]), h), k) for k, r in d.items() if r["cls"] == c)
        print(c, len(x), f"H({h:g})", [f"{a:.4f} {k}" for a, k in x[:2] + x[-2:]], "median %.4f" % np.median([a for a, _ in x]))
