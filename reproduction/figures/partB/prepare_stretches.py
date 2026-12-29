"""训练的每一段改了多少、换来多少，写成 stretches.npz。用法: python reproduction/figures/partB/prepare_stretches.py <score_dense.py 的输出 npz>
一段是同一次训练里任意两个存档之间。局面和续打取自 11 月主批的难分局面，这些训练都没用过，d 为两副同样牌山上 A 减 B 的平均。
改动 = 两招之间选 A 的概率变化的绝对值，对局面取平均。收益 = 概率变化 × d 的平均，即这一段改动让每个难分决定多得多少顺位收益。
图上每点是一段在一份局面上的结果，局面按数据块分成 FOLD 份。斜率 = 收益之和 / 改动之和，区间按数据块重抽。"""
import json, sys
from pathlib import Path
import numpy as np
FOLD = 10; OUT = Path(__file__).resolve().parent; z = np.load(sys.argv[1]); I = {str(a): i for i, a in enumerate(z["names"])}; L, u, ch = z["L"], z["u"], z["chunk"]
d = (u[:, 0] - u[:, 1]).mean(1).astype(np.float32); s = 1 / (1 + np.exp(-(L[:, :, 0] - L[:, :, 1]))); k = np.unique(ch); cut = np.searchsorted(ch, k); assert (np.diff(ch) >= 0).all()
pick = lambda pre, first=None: ([first] if first else []) + sorted(a for a in I if a.startswith(pre))
RUNS = dict(L0=pick("L0_", "pi0"), L0b=pick("L0b_", "pi0"), sym=pick("sym_", "rl_v1"), v2=pick("v2_"), gae=["rl_v1", *pick("gae_1031")])      # 对局训练只取停住以后，即第 250 轮和 rl_v1（第 482 轮）以后
P, G, run, span = [], [], [], []
for r, names in RUNS.items():
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            D = s[I[b]] - s[I[a]]; P.append(np.add.reduceat(np.abs(D), cut)); G.append(np.add.reduceat((D * d).astype(np.float64), cut)); run.append(r); span.append(f"{a}>{b}")
P, G, run = np.array(P, float), np.array(G), np.array(run); n = np.diff(np.r_[cut, len(ch)]).astype(float); fold = np.arange(len(k)) % FOLD; f = lambda X: np.stack([X[:, fold == j].sum(1) / n[fold == j].sum() for j in range(FOLD)], 1)
w = np.random.default_rng(20261223).multinomial(len(k), np.full(len(k), 1 / len(k)), 4000); D = dict(positions=int(n.sum()), stretches={}, slope={}, ends={}); B = {}
for r in [*RUNS, "same", "match"]:
    q = np.isin(run, {"same": ["L0", "L0b", "sym"], "match": ["v2", "gae"]}.get(r, [r])); g, p = G[q].sum(0), P[q].sum(0); B[r] = (w @ g) / (w @ p); D["stretches"][r] = int(q.sum()); D["slope"][r] = [float(1e4 * g.sum() / p.sum()), *(1e4 * np.quantile(B[r], [.025, .975])).tolist()]
    D["ends"][r] = dict(up=float((G[q].sum(1) > 0).mean()), moved=(P[q].sum(1) / n.sum()).min().round(4).item(), moved_max=(P[q].sum(1) / n.sum()).max().round(4).item(), up_fold=float((f(G)[q] > 0).mean()))
D["slope"]["same minus match"] = [D["slope"]["same"][0] - D["slope"]["match"][0], *(1e4 * np.quantile(B["same"] - B["match"], [.025, .975])).tolist()]
D["early"] = {}                                                         # 对局训练停住以前的一截，只进 json，用来核对这种量法量得出对局训练学到的东西
for b in ("rl_v1", "v2_0250"):
    q = s[I[b]] - s[I["pi0"]]; p, g = np.add.reduceat(np.abs(q).astype(float), cut), np.add.reduceat((q * d).astype(np.float64), cut); D["early"]["pi0>" + b] = dict(moved=float(p.sum() / n.sum()), slope=[float(1e4 * g.sum() / p.sum()), *(1e4 * np.quantile((w @ g) / (w @ p), [.025, .975])).tolist()])
np.savez_compressed(OUT / "stretches.npz", run=run, span=np.array(span), moved=f(P), gain=f(G), moved_all=P.sum(1) / n.sum(), gain_all=G.sum(1) / n.sum()); (OUT / "stretches.json").write_text(json.dumps(D, indent=1), encoding="utf-8"); print(json.dumps(D, indent=0).replace("\n", " "))
