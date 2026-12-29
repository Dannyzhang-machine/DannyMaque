"""换对手后，训练信号指的方向变不变。照计划中的麻将实验来，每个终点模型、每种对手（三家都是 L-3 / L0 / L+3）用 10 个训练批次的数据。
续打只掷 k 次，对手接下来 H_ 步的骰子事先定死而玩家看不见。数据分两半，各自从原模型出发更新一次，得到两份独立的新打法。
  gain   更新后在自己这桌进步多少（信号本身学到了没有）
  home   在桌 o 学的，比在别桌学的，在桌 o 多赢多少。est 只用另一半数据估计，是麻将里能算的；exact 由小游戏精确计算
  null   同一桌两半数据学出来的打法互比，应为零
  cos    两桌梯度的夹角余弦，已扣噪声；rel 为同一桌两半梯度的一致程度
  room   对这几桌各自的最好打法互换，精确的针对余地"""
import sys, json, time, dataclasses; from cage import *; from sweep import groups; F_ = torch.nn.functional
def lines(g, ru, ths, warm=6, alpha=.3, steps=8):
    z = np.zeros((1, g.n - 1), int); mix = lambda c, G: ((1 - alpha) * c.float() + alpha * G.onehot(G.focal_q(c[None], z, want_q=False)[2][0]).float()).half(); c0 = g.const_policy([1. / g.A] * g.A)
    for _ in range(warm): c0 = mix(c0, g)
    out = []
    for th in ths:
        G = Race(dataclasses.replace(ru, theta=float(th))); c = c0
        for _ in range(steps): c = mix(c, G)
        out.append(c); del G
    return torch.stack(out)
def main(ru, ths=tuple(range(-3, 4)), N=81920, k=8, H_=3, epochs=3, lr=1e-3, seed=0):
    torch.manual_seed(seed); g = Race(ru); n, S, A, T_, dev = g.n, g.S, g.A, g.T, g.dev; half = (n - 1) / 2; pol = lines(g, ru, ths).float(); pol /= pol.sum(-1, keepdim=True); M = len(ths); opp = [ths.index(t) for t in (-3, 0, 3)]; cum = pol.cumsum(-1)
    rel = torch.stack(g.relidx_t); m = max(len(o) for s in g.out_t for o in s); cp = torch.ones((n, A, m), device=dev); nx = torch.zeros((n, A, m, S), dtype=torch.long, device=dev)
    for s in range(n):
        for a, o in enumerate(g.out_t[s]):
            c = 0.
            for j in range(m):
                p, x = o[min(j, len(o) - 1)]; assert isinstance(p, float); c = c + p; cp[s, a, j] = 1. if j >= len(o) - 1 else c; nx[s, a, j] = x
    U = torch.as_tensor(g.Urank * half, device=dev, dtype=torch.float32); P = torch.as_tensor(g.P, device=dev); feat = lambda x, tau: torch.cat([F_.one_hot(P[x], g.B).flatten(-2).float(), (tau / T_)[..., None], ((tau - 1) // n * n / T_)[..., None]], -1)      # x 为以行动者为首的相对局面
    def move(x, t, a, u): s = t % n; j = (u[:, None] > cp[s][a]).sum(1).clamp(max=m - 1); live = x < S; return torch.where(live, nx[s, a, j, torch.where(live, x, 0)], x)
    def choose(x, t, seat, b, o, u): s = t % n; r = rel[s][torch.where(x < S, x, 0)]; return (u[:, None] > cum[torch.where(seat == s, b, o), T_ - t - 1, r]).sum(1).clamp(max=A - 1)
    @torch.no_grad()
    def collect(b, o):
        B = N; seat = torch.arange(B, device=dev) % n; x = torch.zeros(B, dtype=torch.long, device=dev); X = torch.zeros((T_, B), dtype=torch.long, device=dev)
        for t in range(T_): X[t] = x; x = move(x, t, choose(x, t, seat, b, o, torch.rand(B, device=dev)), torch.rand(B, device=dev))
        tt = torch.arange(T_, device=dev)[:, None]; mine = (X < S) & (tt % n == seat[None]); w = mine.sum(0).float(); pick = (torch.rand((T_, B), device=dev) * mine).argmax(0); x0 = X[pick, torch.arange(B, device=dev)]; q = torch.empty((B, A, k), device=dev)
        hid = torch.rand((2, T_, B), device=dev); lead = tt - pick[None]; fixed = (lead > 0) & (lead <= H_ * n) & (tt % n != seat[None])
        for v in range(k):
            R = torch.where(fixed[None], hid, torch.rand((2, T_, B), device=dev))
            for a in range(A):
                y = x0.clone()
                for t in range(T_): on = t >= pick; act = torch.where(pick == t, a, choose(y, t, seat, b, o, R[1, t])); y = torch.where(on, move(y, t, act, R[0, t]), y)
                q[:, a, v] = U[torch.where(y < S, y, y - S), seat]
        r = rel[seat, x0]; tau = T_ - pick; q = q.mean(-1); p = pol[b, tau - 1, r]; return feat(r, tau), p, q - (p * q).sum(1, keepdim=True), w
    allx = feat(torch.arange(S, device=dev)[None].expand(T_, S), torch.arange(1, T_ + 1, device=dev)[:, None].expand(T_, S))
    def fresh(): torch.manual_seed(seed + 77); z = torch.nn.Sequential(torch.nn.Linear(allx.shape[-1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, A)).to(dev); torch.nn.init.zeros_(z[-1].weight); torch.nn.init.zeros_(z[-1].bias); return z
    new = lambda z, f, p: torch.softmax(z(f) + p.clamp(min=1e-6).log(), -1); res = []
    for b in range(M):
        D = [collect(b, o) for o in opp]; W = [d[3].sum() / N for d in D]; idx = [torch.arange(N, device=dev) % (2 * n) < n, torch.arange(N, device=dev) % (2 * n) >= n]; tab, grad, net = [], {}, {}
        for i, d in enumerate(D):
            for h in (0, 1):
                f, p, q, w = (x[idx[h]] for x in d); z = fresh(); L = len(f); J = (w[:, None] * new(z, f, p) * q).sum(1).mean(); J.backward(); grad[i, h] = torch.cat([z[-1].weight.grad.flatten(), z[-1].bias.grad]).double(); z.zero_grad(); opt = torch.optim.Adam(z.parameters(), lr); torch.manual_seed(seed + 10 * i + h); wn, sc = w / w.mean(), q.std()
                for e in range(epochs):
                    for c in torch.randperm(L, device=dev).split(512): (-(wn[c, None] * new(z, f[c], p[c]) * q[c] / sc).sum(1).mean()).backward(); opt.step(); opt.zero_grad()
                net[i, h] = z
                with torch.no_grad(): tab.append(torch.stack([new(z, allx[t], pol[b, t]) for t in range(T_)]).half())
        z0 = np.zeros((1, n - 1), int); br = [g.onehot(g.focal_q(pol[o][None].half(), z0, want_q=False)[2][0]) for o in opp]
        bank = torch.cat([torch.stack(tab), torch.stack(br), pol[opp].half(), pol[b:b + 1].half()]); V = g.focal_values(bank, np.array([[i] + [9 + j] * (n - 1) for i in list(range(9)) + [12] for j in range(3)]), batch=64).reshape(10, 3) * half      # 新打法 3桌×2半、最优应对 3、原模型 × 对手 3
        N_, E, B0 = V[:6].reshape(3, 2, 3), V[6:9], V[9]; prs = [(i, j) for i in range(3) for j in range(3) if i != j]; est = np.zeros((3, 2, 3, 2)); se = {}
        with torch.no_grad():
            pr = {(j, i, h): new(net[j, h], *D[i][:2]) for i in range(3) for j in range(3) for h in (0, 1)}
            contrib = lambda A_, B_, i, h: (D[i][3][:, None] * (A_ - B_) * D[i][2]).sum(1)[idx[1 - h]]                                # 用 h 半学、另一半评
            hs = {(i, j): [contrib(pr[i, i, h], pr[j, i, h], i, h) for h in (0, 1)] for i, j in prs}; gs = [[contrib(pr[i, i, h], D[i][1], i, h) for h in (0, 1)] for i in range(3)]
        ms = lambda x: (float(sum(y.mean() for y in x) / len(x)), float(sum(y.var() / len(y) for y in x) ** .5 / len(x))); far = [(0, 2), (2, 0)]; r = dict(theta=ths[b])
        for tag, L_ in (("far", far), ("all", prs)):
            a = [ms(hs[x]) for x in L_]; r[f"home_est_{tag}"], r[f"home_se_{tag}"] = float(np.mean([x[0] for x in a])), float(np.sum([x[1] ** 2 for x in a]) ** .5 / len(a)); r[f"home_exact_{tag}"] = float(np.mean([N_[i, h, i] - N_[j, h, i] for i, j in L_ for h in (0, 1)])); r[f"room_{tag}"] = float(np.mean([E[i, i] - E[j, i] for i, j in L_]))
        a = [ms(x) for x in gs]; r["gain_est"], r["gain_se"] = float(np.mean([x[0] for x in a])), float(np.sum([x[1] ** 2 for x in a]) ** .5 / 3); r["gain_exact"] = float(np.mean([N_[i, h, i] - B0[i] for i in range(3) for h in (0, 1)])); r["gain_max"] = float(np.mean([E[i, i] - B0[i] for i in range(3)])); r["null_exact"] = float(np.mean([abs(N_[i, 0, i] - N_[i, 1, i]) for i in range(3)]))
        dot = lambda x, y: float(grad[x] @ grad[y]); s = [dot((i, 0), (i, 1)) for i in range(3)]; X = (dot((0, 0), (2, 1)) + dot((0, 1), (2, 0))) / 2; r["cos"] = X / max(s[0] * s[2], 1e-30) ** .5 if s[0] > 0 and s[2] > 0 else float("nan"); r["rel"] = float(np.mean([s[i] / (dot((i, 0), (i, 0)) * dot((i, 1), (i, 1))) ** .5 for i in range(3)])); r["n"] = float(sum(W) / 3); res.append(r)
    return res
if __name__ == "__main__":
    ALL = {a: v for gr in groups().values() for a, v in gr.items()}; sd = int(__import__("os").environ.get("SEED", 0)); O = H / f"results/arrow/s{sd}"; O.mkdir(parents=True, exist_ok=True); N3 = [x for x in sorted(ALL) if ALL[x].n > 2]; k, m = map(int, sys.argv[1:3])
    for x in (sys.argv[3:] or N3[k::m]):
        if (O / f"{x}.json").exists(): continue
        t0 = time.time(); r = main(ALL[x], seed=sd); json.dump(r, open(O / f"{x}.json", "w")); print(f"{x} {time.time()-t0:.0f}s", *[f"\n   模型{q['theta']:+d} 进步 {q['gain_est']:.3f}±{q['gain_se']:.3f} 精确 {q['gain_exact']:.3f}/最多 {q['gain_max']:.3f} | 主场 {q['home_est_far']:+.4f}±{q['home_se_far']:.4f} 精确 {q['home_exact_far']:+.4f} 余地 {q['room_far']:.3f} | 自比 {q['null_exact']:.4f} | 余弦 {q['cos']:.2f} 两半 {q['rel']:.2f}" for q in r], flush=True); torch.cuda.empty_cache()
