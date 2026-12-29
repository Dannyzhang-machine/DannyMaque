"""逐规则精确计算，只存原始数。用法: run.py 第几个 共几个 [组名或规则名...]；环境变量 V17_OUT 指定输出目录。已有的跳过。
每个规则存一份 npz：
  V[m,t]    打法 m 坐进第 t 桌的平均成绩。m = 0..4 五种风格，5 这个规则自己的均衡（圆点），6..10 针对五张同质桌的精确最优应对
  best[t]   第 t 桌的精确最高分（三角）；T[t] 该桌三家的风格编号（下家、对家、上家）
  seat[m,j] 打法 m 坐进同质桌 j 时四家各自的成绩；hit[m,j] 自己的决策里选打人的比例
  body[k]   对手照 θ=0、-3、+3 时可行域的顶点（自己、下家、对家、上家的平均顺位）；W 方向
成绩都是名次计分（零均值），half·差 = 名次。"""
import dataclasses, itertools, json, os, sys, time
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "v15_body"), str(H.parent / "v11_rules")]
from game import Race2, Rules2, TH, equilibrium
from cage import cage, directions
B = Rules2(); rep = dataclasses.replace
P14 = (0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0)

def groups():
    G = {"base": {"base": B}}
    dial = lambda tag, ru, ps=P14: {f"{tag}_p{p:g}": rep(ru, ph=p) for p in ps}
    G["any"] = dial("any", rep(B, D=1))
    G["leader"] = dial("leader", rep(B, D=1, target="leader"))
    G["rev"] = dial("rev", rep(B, D=1, rev=True))
    for s in (0.3, 0.7): G[f"safe{s:g}"] = {f"safe{s:g}_none": rep(B, ps=s), **dial(f"safe{s:g}", rep(B, D=1, ps=s))}
    G["D2"] = dial("D2", rep(B, D=2), (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0))
    G["cost"] = dial("cost1", rep(B, D=1, c=1))
    G["n3"] = {"n3_none": rep(B, n=3), **dial("n3", rep(B, n=3, D=1))}
    for D in (1, 2): G[f"forced{D}"] = dial(f"forced{D}", rep(B, D=D, target="forced"), (0.25, 0.5, 0.75, 1.0))
    for g in (2, 4): G[f"deal{g}"] = {f"deal{g}_q{q:g}": rep(B, qd=q, g=g) for q in (0.1, 0.25, 0.5, 0.75, 1.0)}
    G["theta"] = {f"theta{t:+d}": rep(B, theta=float(t)) for t in (-3, -2, -1, 1, 2, 3)}
    G["thetahit"] = {f"thetahit{t:+d}": rep(B, theta=float(t), D=1) for t in (-3, -2, -1, 1, 2, 3)}
    G["length"] = {f"N{N}": rep(B, N=N, R=3 * N) for N in (4, 5, 6, 7, 9, 10, 11)}
    G["premium"] = {f"prem{m:g}": rep(B, pr=m * B.ps / B.r) for m in (0.7, 0.85, 1.15, 1.3)}
    G["horizon"] = {f"horizon{t:+d}": rep(B, end="horizon", R=12, theta=float(t)) for t in (-3, 0, 3)}
    from sweep import groups as old
    G["old"] = {f"old_{k}": Rules2(**dataclasses.asdict(v)) for gr in old().values() for k, v in gr.items() if v.n > 2 and v.D > 0}
    return G

@torch.no_grad()
def measure(ru):
    g = Race2(ru); n = g.n; m = len(TH); acts = [equilibrium(Race2(rep(ru, theta=t))) for t in TH] + [equilibrium(g)]
    style = torch.stack([g.onehot(a) for a in acts]); T = np.array(list(itertools.product(range(m), repeat=n - 1)))
    best = []; br = []
    for i in range(0, len(T), 32):
        _, v, a = g._focal_q(style, torch.as_tensor(T[i:i + 32], device=g.dev), False); best.append(v.cpu().numpy())
        br += [(int(T[i + j][0]), a[j].clone()) for j in range(len(a)) if (T[i + j] == T[i + j][0]).all()]
    best = np.concatenate(best); br = [a for _, a in sorted(br, key=lambda x: x[0])]; assert len(br) == m
    bank = torch.cat([style, torch.stack([g.onehot(a) for a in br])]); K = len(bank)
    V = np.stack([g.focal_values(bank, np.c_[np.full(len(T), k), T], batch=256) for k in range(K)])
    assert (V <= best + 2e-5).all(), float((V - best).max())
    home = [int(np.flatnonzero((T == j).all(1))[0]) for j in range(m)]
    assert np.allclose(V[[6 + j for j in range(m)], home], best[home], atol=2e-5)                     # 最优应对重新估值一致
    ex = float(g._focal_q(style, torch.full((1, n - 1), 5, device=g.dev), False)[1][0]); assert abs(ex) < 2e-5, ex   # 均衡不可剥削
    rows = [(k, j) for k in range(K) for j in range(m)]; seats = np.array([[k if (r - s) % n == 0 else j for r in range(n)] for k, j in rows for s in range(n)])
    U = g.evaluate(bank, seats, 256).reshape(len(rows), n, n); seat = np.stack([np.mean([U[:, s, (s + r) % n] for s in range(n)], 0) for r in range(n)], -1).reshape(K, m, n)
    hit = np.zeros((K, m))
    if g.A > 2:
        for i in range(0, len(seats), 32):
            occ = g.occupancy(bank, seats[i:i + 32])
            for r in range(len(occ)):
                k, j = rows[(i + r) // n]; s = (i + r) % n; ts = torch.arange(s, g.T, n, device=g.dev); o = occ[r, ts]
                a = bank[k][g.T - ts - 1][:, g.relidx_t[s]]; hit[k, j] += float((o * a[..., 2:].sum(-1).float()).sum() / o.sum()) / n
    W = directions(n); body = np.stack([cage(g, style[k], W) for k in (0, 1, 4)])
    return dict(V=V, best=best, T=T, seat=seat, hit=hit, body=body, W=W)

if __name__ == "__main__":
    k, K = int(sys.argv[1]), int(sys.argv[2]); out = Path(os.environ.get("V17_OUT", H / "results")); out.mkdir(parents=True, exist_ok=True)
    G = groups(); todo = [(a, ru) for gn, gr in G.items() for a, ru in gr.items() if not sys.argv[3:] or gn in sys.argv[3:] or a in sys.argv[3:]]
    for name, ru in todo[k::K]:
        f = out / f"{name}.npz"
        if f.exists(): continue
        t0 = time.time(); r = measure(ru); tmp = out / f".{name}.npz"; np.savez(tmp, rules=json.dumps(dataclasses.asdict(ru)), **r); os.replace(tmp, f)
        d = (r["best"] - r["V"][5]) * (ru.n - 1) / 2; print(f"{name} 距离 {d.mean():.4f} 最大 {d.max():.4f} {time.time() - t0:.0f}s 显存 {torch.cuda.max_memory_allocated() / 1e9:.1f}G", flush=True)
