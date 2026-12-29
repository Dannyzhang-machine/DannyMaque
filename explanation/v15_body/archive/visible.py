"""带噪声、带隐藏信息的小游戏，检验"看得见的变化学不学得会"。
续打只掷 k 次。对手接下来 H 步的骰子事先定死（像对手的手牌），所有续打共用，玩家看不见。骰子猜不出来，所以精确答案不变（cross.py 的 home_real）。
两个同样的网络，同样的数据和训练：m 学每个动作值多少，d 学换对手（θ=-3 与 θ=+3 各三家）后价值改变多少。在没见过的对局上检验：
  value  m 解释了动作价值真实差别的几成      change  d 解释了价值改变的几成（分母含看不见的部分，由两份独立牌山无偏估计）
  learn  按 m+d/2 与 m-d/2 选动作，各在主场多赢多少（留出对局上无偏）      real  精确答案"""
import sys; sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 2)[0]); import sys, json, time, dataclasses; from cage import *; from sweep import groups
def main(name, ru, N=600_000, k=2, H_=3, base=0., seed=0, epochs=6):
    torch.manual_seed(seed); g = Race(ru); n, S, A, T_, dev = g.n, g.S, g.A, g.T, g.dev; half = (n - 1) / 2; pol = torch.stack([spe(Race(dataclasses.replace(ru, theta=t)))[0].argmax(-1) for t in (base, -3., 3.)])      # 策略,剩余步,相对局面
    rel = torch.stack(g.relidx_t); m = max(len(o) for s in g.out_t for o in s); cp = torch.ones((n, A, m), device=dev); nx = torch.zeros((n, A, m, S), dtype=torch.long, device=dev)
    for s in range(n):
        for a, o in enumerate(g.out_t[s]):
            c = 0.
            for j in range(m):
                p, x = o[min(j, len(o) - 1)]; assert isinstance(p, float); c = c + p if j < len(o) else 1.; cp[s, a, j] = 1. if j >= len(o) - 1 else c; nx[s, a, j] = x
    U = torch.as_tensor(-g.Urank * half, device=dev, dtype=torch.float32)
    ar = torch.arange(S, device=dev); QX = torch.zeros((2, T_, S, A), device=dev)                    # 精确的看得见部分：玩家只知道进度时每个动作的价值
    for o in (0, 1):
        for d in range(n):
            ext = U[:, d].double().repeat(2)[None, :, None].clone()
            for t in range(T_ - 1, -1, -1):
                s = t % n; qq = torch.stack(g._step_values(ext, s), 2)[0, :, :, 0]; r = g.relidx_t[s]; tau = T_ - t - 1
                if s == d: QX[o, tau, r] = (qq - qq.mean(1, keepdim=True)).float()
                ext[0, :S, 0] = qq[ar, pol[0 if s == d else o + 1][tau][r]]
    def step(x, t, a, u):
        s = t % n; live = x < S; y = x.clamp(max=S - 1) if False else torch.where(live, x, x - S); j = (u[:, None] > cp[s][a]).sum(1).clamp(max=m - 1); return torch.where(live, nx[s, a, j, y], x)
    def who(t, x, seat, opp): s = t % n; y = torch.where(x < S, x, x - S); r = rel[s][y]; return pol[torch.where(seat == s, 0, opp), T_ - t - 1, r]
    def collect(N, opp):
        out = []
        for i in range(0, N, 100_000):
            B = min(100_000, N - i); seat = torch.arange(B, device=dev) % n; x = torch.zeros(B, dtype=torch.long, device=dev); X = torch.zeros((T_, B), dtype=torch.long, device=dev)
            for t in range(T_): X[t] = x; x = step(x, t, who(t, x, seat, opp), torch.rand(B, device=dev))
            tt = torch.arange(T_, device=dev)[:, None]; mine = (X < S) & (tt % n == seat[None]); w = mine.sum(0); pick = (torch.rand((T_, B), device=dev) * mine).argmax(0); q = torch.empty((B, A, 2, k), device=dev); x0 = X[pick, torch.arange(B, device=dev)]
            hid = torch.rand((T_, B), device=dev); lead = tt - pick[None]; fixed = (lead > 0) & (lead <= H_ * n) & (tt % n != seat[None])
            for v in range(k):
                R = torch.where(fixed, hid, torch.rand((T_, B), device=dev))
                for a in range(A):
                    for o in (0, 1):
                        y = x0.clone()
                        for t in range(T_):
                            on = t >= pick; act = torch.where(pick == t, a, who(t, y, seat, o + 1)); y = torch.where(on, step(y, t, act, R[t]), y)
                        q[:, a, o, v] = U[torch.where(y < S, y, y - S), seat]
            q -= q.mean(1, keepdim=True); P = torch.as_tensor(g.P, device=dev); prog = P[x0]; prog = prog.gather(1, (seat[:, None] + torch.arange(n, device=dev)) % n); f = torch.cat([torch.nn.functional.one_hot(prog, g.B).flatten(1).float(), ((T_ - pick) / T_)[:, None]], 1); bon = 1e-5 * torch.nn.functional.one_hot(pol[0, T_ - pick - 1, rel[seat, x0]], A).float(); out.append((f, q, w.float(), QX[:, T_ - pick - 1, rel[seat, x0]].permute(1, 2, 0), bon))
        return [torch.cat(z) for z in zip(*out)]
    D = [collect(N // 2, o) for o in (1, 2)]; V = [collect(max(N // 4, 200_000), o) for o in (1, 2)]; F, Q = (torch.cat([d[i] for d in D]) for i in (0, 1)); W = torch.cat([d[2] for d in D]); W = W / W.mean()
    tgt = {"m": Q.mean((2, 3)), "d": (Q[:, :, 0] - Q[:, :, 1]).mean(2)}; net = {}
    for key, y in tgt.items():
        sc = y.std(); torch.manual_seed(seed); z = torch.nn.Sequential(torch.nn.Linear(F.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, A)).to(dev); opt = torch.optim.AdamW(z.parameters(), 2e-3, weight_decay=1e-2); bs = 4096; tot = epochs * (len(F) // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=tot)
        for e in range(epochs):
            p = torch.randperm(len(F), device=dev)
            for i in range(len(F) // bs): b = p[i * bs:(i + 1) * bs]; h = z(F[b]); h = h - h.mean(1, keepdim=True); (W[b, None] * (h - y[b] / sc) ** 2).mean().backward(); opt.step(); opt.zero_grad(); sch.step()
        net[key] = lambda x, z=z, sc=sc: torch.cat([(lambda h: h - h.mean(1, keepdim=True))(z(c)) for c in x.split(65536)]) * sc
    with torch.no_grad():
        P = [(net["m"](v[0]), net["d"](v[0])) for v in V]; ex = lambda f, q1, q2, w: ((w[:, None] * (2 * f * (q1 + q2) / 2 - f * f)).sum(), (w[:, None] * q1 * q2).sum()); mid = k // 2; r = {}
        for key, i, y in (("value", 0, lambda q: q.mean(2)), ("change", 1, lambda q: q[:, :, 0] - q[:, :, 1])):
            e = [ex(P[j][i], y(V[j][1][..., :mid].mean(-1)), y(V[j][1][..., mid:].mean(-1)), V[j][2]) for j in (0, 1)]; r[key] = float((e[0][0] + e[1][0]) / (e[0][1] + e[1][1])); r[key + "_rms"] = float(((e[0][1] + e[1][1]) / (V[0][2].sum() + V[1][2].sum()) / A).clamp(min=0) ** .5)
        PX = [(v[3].mean(2), v[3][:, :, 0] - v[3][:, :, 1]) for v in V]
        for key, i, y in (("value", 0, lambda q: q.mean(2)), ("change", 1, lambda q: q[:, :, 0] - q[:, :, 1])):
            e = [ex(PX[j][i], y(V[j][1][..., :mid].mean(-1)), y(V[j][1][..., mid:].mean(-1)), V[j][2]) for j in (0, 1)]; r[key + "_ceiling"] = float((e[0][0] + e[1][0]) / (e[0][1] + e[1][1]))
        for tag, P in (("exact", PX), ("learn", P)):
          G, E2 = [], []
          for j in (0, 1):
            f, d = P[j]; f = f + V[j][4]; own, oth = (f + d / 2, f - d / 2) if j == 0 else (f - d / 2, f + d / 2); q = V[j][1][:, :, j].mean(-1); x = V[j][2] * (q.gather(1, own.argmax(1)[:, None]) - q.gather(1, oth.argmax(1)[:, None]))[:, 0]; G.append(float(x.mean())); E2.append(float(x.var() / len(x)))
          r[tag], r["se"] = sum(G) / 2, sum(E2) ** .5 / 2
        dq = Q[:, :, 0] - Q[:, :, 1]; r["noise_over_change"] = float(((dq[..., 0] - dq[..., 1]).std() / 2 ** .5) / max(r["change_rms"], 1e-9))
    return r
if __name__ == "__main__":
    ALL = {a: v for gr in groups().values() for a, v in gr.items()}; out = H / "archive/results/visible"; out.mkdir(exist_ok=True); harm = json.load(open(H.parent / "v11_rules/results/harm.json")); N = int(sys.argv[1]); names = sys.argv[2:]
    for x in names:
        t0 = time.time(); r = main(x, ALL[x], N); r["real"] = json.load(open(H / f"results/cross/{x}.json"))["E"]["home_real"]; r["cls"] = harm[x]["cls"]; json.dump(r, open(out / f"{x}_{N}.json", "w")); print(f"{x:16s}{r['cls']:6s} real {r['real']:.3f} 用精确价值 {r['exact']:.3f} learn {r['learn']:.3f}±{r['se']:.3f} | value {r['value']:.2f}/{r['value_ceiling']:.2f} change {r['change']:.2f}/{r['change_ceiling']:.2f} | 每手改变 {r['change_rms']:.3f} 噪声倍数 {r['noise_over_change']:.0f} {time.time()-t0:.0f}s", flush=True); torch.cuda.empty_cache()
