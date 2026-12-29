"""按次选概率（两招有多难分）分箱，取两招结果之差的分布、真实差距和改招比例，写成 river.npz。只读归档。用法（仓库根目录）: python reproduction/figures/partB/prepare_river.py
续打来自 11 月主批，次选不低于 5% 的 786,848 个局面和低于 5% 的 523,200 个对照局面，每招两副牌山。"""
import io, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / "reproduction/analysis"))
from recheck import records  # noqa: E402
names = ("v2_it250", "v2_it500", "v2_it750", "rl_v2_final")
def play():
    P, U = [], []
    for _, d in records("4080/rollouts", lambda s: "/diagnosis/data/chunk_" in s):
        with np.load(io.BytesIO(d)) as z: P.append(z["top_p"][:, 1].astype(np.float32)); U.append(z["u"][:, :2].astype(np.float32))
    return np.concatenate(P), np.concatenate(U), len(P)
def one(d):
    with np.load(io.BytesIO(d)) as z:
        ok = z["mask"].sum(1) >= 2; lp = [np.where(np.isfinite(q := z["lp_" + n][ok].astype(np.float32)), q, -np.inf) for n in names]
    t = np.array([q.argmax(1) for q in lp]); return np.exp(np.partition(lp[0], -2, axis=1)[:, -2]), t[0] != t[1], np.where(t[3] == t[0], 0, np.where(t[3] == t[1], 1, 2))
def flips():
    with ThreadPoolExecutor(3) as ex: return [np.concatenate(q) for q in zip(*ex.map(one, [d for _, d in records("3090/decisions-and-results", lambda s: "/campaign/probe/decisions/chunk_" in s)]))]
with ThreadPoolExecutor(2) as ex: (p, u, chunks), (fp, ch, end) = [j.result() for j in (ex.submit(play), ex.submit(flips))]
print("positions", len(p), "close", (p >= .05).sum(), "p range", np.quantile(p, [0, .01, .1, .5, .9, 1]).round(5), "decisions", len(fp))
same = u[:, 0] - u[:, 1]; other = u[:, 0] - u[:, 1, ::-1]; lead = same.mean(1)
edges = np.concatenate([np.geomspace(.002, .05, 13), np.linspace(.05, .5, 25)[1:]]); Q = np.array([.02, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .98])
R = {k: [] for k in ("x", "n", "same", "other", "lead", "se", "gap", "zero", "flip")}
for lo, hi in zip(edges, edges[1:]):
    k = (p >= lo) & (p < hi); f = (fp >= lo) & (fp < hi); s, o = same[k], other[k]
    if k.sum() < 200: print("thin bin", lo, hi, k.sum())
    R["x"].append(p[k].mean()); R["n"].append(k.sum()); R["same"].append(np.quantile(s, Q)); R["other"].append(np.quantile(o, Q)); R["lead"].append(lead[k].mean()); R["se"].append(lead[k].std() / k.sum() ** .5)
    R["gap"].append(max((s[:, 0] * s[:, 1]).mean(), 0) ** .5); R["zero"].append([(s == 0).mean(), (o == 0).mean()]); R["flip"].append([(ch[f] & (end[f] == j)).mean() for j in range(3)])
r = np.random.default_rng(20261223); cell = np.digitize(p, np.linspace(0, .5, 101)) - 1; w = np.flatnonzero((p >= .0005) & (p < .5)); w = r.permutation(w); w = w[np.argsort(cell[w], kind="stable")]; g = np.concatenate([q[:140] for q in np.split(w, np.cumsum(np.bincount(cell[w], minlength=100))[:-1])])
np.savez_compressed(OUT / "river.npz", dots=np.stack([p[g], same[g, 0], other[g, 0]]), edges=edges, q=Q, **{k: np.array(v) for k, v in R.items()})
for i in range(0, 36, 3): print("p2 %.3f n %6d lead %.4f+-%.4f gap %.3f | other 10-90 %.2f..%.2f same 10-90 %.2f..%.2f | zero same %.2f | flip %.3f" % (R["x"][i], R["n"][i], R["lead"][i], R["se"][i], R["gap"][i], R["other"][i][2], R["other"][i][-3], R["same"][i][2], R["same"][i][-3], R["zero"][i][0], sum(R["flip"][i])))
