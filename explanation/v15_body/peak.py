"""同一个打法换桌以后离最高点有多远。最高点 = 知道这一桌是谁时的精确最优应对；差距 = 不看对手是谁要付的代价（名次）。
高手：各自按 θ∈{-3,-1.5,0,1.5,3} 的计分求出的精确均衡，都在认真赢，只是风格不同（对应麻将的 L−3..L+3）；一律按 θ=0 的平均顺位评价。
极端对手：乱选 U、只求稳 S、只冒险 K。全部精确计算，无抽样。"""
import sys, json, time, itertools, dataclasses; from cage import *
TH = [0., -3., -1.5, 1.5, 3.]
def run(name, ru):
    g = Race(ru); half = (g.n - 1) / 2; n = g.n; bank = []
    for th in TH: p, _, k = spe(Race(dataclasses.replace(ru, theta=th))); assert k is not None; bank.append(p)
    A = g.A; one = torch.eye(A, device=g.dev); bank += [torch.full_like(bank[0], 1. / A)] + [one[a].expand_as(bank[0]).contiguous() for a in (0, 1)]; bank = torch.stack(bank)
    out = {}
    for lab, ids in (("skilled", range(5)), ("extreme", (5, 6, 7))):
        T = np.array(list(itertools.product(ids, repeat=n - 1))); BR = np.concatenate([g._focal_q(bank, torch.as_tensor(T[i:i+32], device=g.dev), False)[1].cpu().numpy() for i in range(0, len(T), 32)])
        V = np.stack([g.focal_values(bank, np.c_[np.full(len(T), m), T], batch=128) for m in range(5)], 1)   # 桌 × 打法
        assert (V <= BR[:, None] + 1e-5).all(); R = (BR[:, None] - V) * half; best = R.mean(0).argmin()
        dif = [(V[:, a] - V[:, b]) * half for a, b in itertools.combinations(range(5), 2)]
        flip = np.mean([min((d > 1e-5).mean(), (d < -1e-5).mean()) for d in dif]); fix = np.array([(d.mean()) for d in dif]); sp = np.array([d.std() for d in dif])
        out[lab] = dict(tables=len(T), regret_E_mean=R[:, 0].mean(), regret_E_max=R[:, 0].max(), best_single=TH[best], regret_best_mean=R[:, best].mean(), own_E_min=((n+1)/2 - V[:, 0]*half).min(), own_E_max=((n+1)/2 - V[:, 0]*half).max(), flip=flip, carry=float((sp**2).sum()**.5 / ((fix**2).sum()**.5 + 1e-12)), spread=np.ptp(V.mean(0)) * half)
    bv = {k: {a: (round(float(b), 4)) for a, b in v.items()} for k, v in out.items()}; json.dump(bv, open(H / f"results/peak_{name}.json", "w")); return bv
if __name__ == "__main__":
    from sweep import groups; ALL = {k: v for gr in groups().values() for k, v in gr.items()}; ALL.update(R4)
    for name in sys.argv[1:]:
        t0 = time.time(); b = run(name, ALL[name]); print(name, f"{time.time()-t0:.0f}s"); [print("   ", k, v) for k, v in b.items()]; sys.stdout.flush()
