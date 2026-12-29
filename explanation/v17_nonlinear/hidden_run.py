"""暗牌版逐规则计算。用法: hidden_run.py 第几个 共几个 [规则名或组名...]；V17_OUT 指定输出目录。规则与 run.py 同名同义，人数改为三人。
每个 (规则, 看到什么) 存一份 npz：V/best/T/hit/body/W 含义同 run.py，另有
  ex 五种风格与圆点还能单独多得多少（0 为精确均衡）；blind[t] 不知道是哪一桌、对全部桌平均最好的一个打法在各桌的成绩；spread 不同起点找到的最高分之差"""
import dataclasses, itertools, json, os, sys, time
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H), str(H.parent / "v15_body"), str(H.parent / "v11_rules")]
from game import Rules2, TH
from hidden import Hidden
B = Rules2(n=3); rep = dataclasses.replace; P = (0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0)
def groups():
    dial = lambda tag, ru, ps=P: {f"{tag}_p{p:g}": rep(ru, ph=p) for p in ps}; G = {"base": {"base": B}, "any": dial("any", rep(B, D=1)), "leader": dial("leader", rep(B, D=1, target="leader"))}
    for s in (0.3, 0.7): G[f"safe{s:g}"] = {f"safe{s:g}_none": rep(B, ps=s), **dial(f"safe{s:g}", rep(B, D=1, ps=s))}
    G["D2"] = dial("D2", rep(B, D=2), (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0)); G["cost"] = dial("cost1", rep(B, D=1, c=1))
    G["passive"] = {**{f"forced{D}_p{p:g}": rep(B, D=D, target="forced", ph=p) for D in (1, 2) for p in (0.5, 1.0)}, **{f"deal{g}_q{q:g}": rep(B, qd=q, g=g) for g in (2, 4) for q in (0.25, 0.5, 1.0)}}
    G["plain"] = {**{f"theta{t:+d}": rep(B, theta=float(t)) for t in (-3, -1, 1, 3)}, **{f"N{N}": rep(B, N=N, R=3 * N) for N in (5, 6, 10)}, **{f"prem{m:g}": rep(B, pr=m * B.ps / B.r) for m in (0.7, 1.3)}}
    return G
def directions(m=37):
    lam = np.r_[-np.geomspace(1e3, 1e-2, 14), 0., np.geomspace(1e-2, 1e3, 22)]; b = np.array([1., -1.]) / 2**.5
    W = np.array([np.r_[-l, a * b] for a in (-1, 1) for l in lam]); return W
@torch.no_grad()
def measure(ru, view, starts=3):
    s = Hidden(ru, view.removesuffix('_rm')); n, m = s.n, len(TH); bank, ex = s.equilibria(TH + [ru.theta], method='rm' if view.endswith('_rm') else 'fp'); T = np.array(list(itertools.product(range(m), repeat=n - 1))); L = len(T); one = np.tile(np.eye(n)[0], (L, 1))
    rng = torch.Generator(s.dev).manual_seed(0); init = [bank[5].argmax(-1), torch.zeros_like(bank[5].argmax(-1))] + [torch.randint(0, 2, bank[5].shape[:2], generator=rng, device=s.dev) for _ in range(starts - 2)]
    r = [s.best(bank, T, one, i[None].expand(L, -1, -1)) for i in init]; v = torch.stack([x[0] for x in r]); k = v.argmax(0); act = torch.stack([x[1] for x in r])[k, torch.arange(L, device=s.dev)]
    # 圆点：不知道是哪一桌，对全部桌平均最好的一个打法。另用三张桌的最优应对当起点。再从圆点出发给每桌找一遍，保证三角不低于圆点
    b = [s.best(bank, T, one, i[None], group=np.zeros(L, int)) for i in init + [act[0], act[L // 2], act[-1]]]; sc = [float(x[0].mean()) for x in b]; j = int(np.argmax(sc))
    z = s.best(bank, T, one, b[j][1].expand(L, -1, -1)); up = z[0] > v.max(0).values + 1e-12; act[up] = z[1][up]; v = torch.cat([v, z[0][None]])
    home = [int(np.flatnonzero((T == q).all(1))[0]) for q in range(m)]; full = torch.cat([bank, torch.nn.functional.one_hot(act[home], s.A).double()]); K = len(full)
    V, hit = s.value(full, [(a, *t) for a in range(K) for t in T], hit=True); V = V[:, 0].reshape(K, L); hit = hit.reshape(K, L)[:, home]
    best = np.maximum(v.max(0).values.cpu().numpy(), V.max(0)); W = directions(); half = (n - 1) / 2; body = []
    for q in (0, 1, 4):
        o = np.full((len(W), n - 1), q); c = []
        for i in (bank[5].argmax(-1), init[2]):
            a = s.best(bank, o, -W, i[None].expand(len(W), -1, -1))[1]; f = torch.nn.functional.one_hot(a, s.A).double(); x = []                    # W 作用在顺位上，成绩越高顺位越小
            for z in range(0, len(W), 37): x.append(s.value(torch.cat([bank[q:q + 1], f[z:z + 37]]), [(1 + y, *[0] * (n - 1)) for y in range(len(f[z:z + 37]))]))
            c.append((n + 1) / 2 - half * np.concatenate(x))
        c = np.stack(c); body.append(c[(c * W).sum(-1).argmax(0), np.arange(len(W))])
    return dict(V=V, best=best, T=T, hit=hit, body=np.stack(body), W=W, ex=ex, blind=b[j][0].cpu().numpy(), spread=(v.max(0).values - v.min(0).values).cpu().numpy(), spread_blind=max(sc) - min(sc), hit_blind=s.value(torch.cat([bank, torch.nn.functional.one_hot(b[j][1], s.A).double()]), [(6, *t) for t in T], hit=True)[1], ok=np.array([x[2] for x in r + b]))
if __name__ == "__main__":
    k, K = int(sys.argv[1]), int(sys.argv[2]); out = Path(os.environ.get("V17_OUT", H / "hidden")); out.mkdir(parents=True, exist_ok=True)
    todo = [(a, ru, v) for gn, gr in groups().items() for a, ru in gr.items() if not sys.argv[3:] or gn in sys.argv[3:] or a in sys.argv[3:] for v in ("open", "flag", "dark") + (("flag_rm", "dark_rm") if gn == "any" else ())]
    for name, ru, view in todo[k::K]:
        f = out / f"{name}__{view}.npz"
        if f.exists(): continue
        t0 = time.time(); r = measure(ru, view); np.savez(out / f".{f.name}", rules=json.dumps(dataclasses.asdict(ru)), view=view, **r); os.replace(out / f".{f.name}", f); h = (ru.n - 1) / 2
        print(f"{name:12s} {view} 圆点到三角 {(r['best'] - r['blind']).mean() * h:.4f} 均衡打法到三角 {(r['best'] - r['V'][5]).mean() * h:.4f} 未均衡 {r['ex'].max() * h:.1e} 起点差 {r['spread'].max() * h:.4f}/{r['spread_blind'] * h:.4f} 收敛 {r['ok'].all()} {time.time() - t0:.0f}s", flush=True)
