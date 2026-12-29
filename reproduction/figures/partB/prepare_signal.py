"""训练听到的两招之差，有多少在新牌山上还在，写成 signal.npz 和 signal.json。用法（仓库根目录）: python reproduction/figures/partB/prepare_signal.py
取自 10 月续打的 3,624 个难分局面（归档 review/flow.npz），两招为 rl_v1 的首选和次选，每招 16 副牌山。随机把牌山分成两半，一半给信号，另一半只用来核对，两半再互换一次。斜率用 40 次随机分半的平均。
match  一场对局的量，每招各一副不同的牌山。same  训练实际用的量，两招同在八副牌山上。中间两种只进 json，用来分开“共用牌山”和“多打几副”各起多大作用。"""
import json
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent; z = np.load(OUT / "review/flow.npz"); a, b = z["first"], z["second"]; n = len(a); g = np.random.default_rng(20261223)
KIND = dict(match=(1, False), shared_one=(1, True), apart_four=(4, False), same=(8, True)); T = {k: np.zeros((3, n)) for k in KIND}; dots = {}; SPLITS = 40
for r in range(SPLITS):
    p = np.argsort(g.random((n, 16)), 1); u, v = np.take_along_axis(a, p, 1), np.take_along_axis(b, p, 1)
    for k, (m, share) in KIND.items():
        for h, q in enumerate((np.arange(16), np.r_[8:16, 0:8])):
            x, y = u[:, q[:m]].mean(1) - v[:, q[:m] if share else q[m:2 * m]].mean(1), (u - v)[:, q[8:]].mean(1); T[k] += [x * y, x * x, y * y]
            if r == 0: dots.setdefault(k, []).append((x, y))                                     # 图上只画第一次分半
w = g.multinomial(n, np.full(n, 1 / n), 4000); D = dict(positions=n, splits=SPLITS)
for k, (c, v, e) in T.items(): D[k] = dict(slope=[float(c.sum() / v.sum()), *np.quantile((w @ c) / (w @ v), [.025, .975]).tolist()], spread=float((v.sum() / n / SPLITS / 2) ** .5), corr=float(c.sum() / (v.sum() * e.sum()) ** .5))
# 按听到的差距等宽分组，每组在新牌山上的平均差距，同样平均 40 次分半，区间按局面重抽。列为 听到的差距、新牌山上的差距、下限、上限、每次分半的平均局面数
g = np.random.default_rng(20261223); EDGE = dict(match=np.r_[-9, np.arange(-.55, .56, .1), 9], same=np.r_[-9, np.arange(-.225, .226, .05), 9]); A = {k: np.zeros((3, len(e) - 1, n)) for k, e in EDGE.items()}; j = np.arange(n); curve, small = {}, {}
for r in range(SPLITS):
    p = np.argsort(g.random((n, 16)), 1); u, v = np.take_along_axis(a, p, 1), np.take_along_axis(b, p, 1)
    for k, e in EDGE.items():
        m, share = KIND[k]
        for q in (np.arange(16), np.r_[8:16, 0:8]):
            x, y = u[:, q[:m]].mean(1) - v[:, q[:m] if share else q[m:2 * m]].mean(1), (u - v)[:, q[8:]].mean(1); i = np.digitize(x, e) - 1
            for c, t in enumerate((np.ones(n), x, y)): A[k][c, i, j] += t
            Z = small.setdefault(k, np.zeros((3, n))); h = np.abs(x) < .225; Z += [h * x * y, h * x * x, h]
for k, (N, X, Y) in A.items(): curve["curve_" + k] = np.c_[X.sum(1) / N.sum(1), Y.sum(1) / N.sum(1), np.nanquantile((w @ Y.T) / (w @ N.T), [.025, .975], axis=0).T, N.sum(1) / SPLITS / 2]
for k, (c, v, h) in small.items(): D[k]["slope_below_0.225"] = [float(c.sum() / v.sum()), *np.quantile((w @ c) / (w @ v), [.025, .975]).tolist()]; D[k]["share_below_0.225"] = float(h.mean() / SPLITS / 2)     # 去掉听到的差距特别大的少数局面以后
np.savez_compressed(OUT / "signal.npz", **{k: np.concatenate(dots[k], 1) for k in ("match", "same")}, **curve); (OUT / "signal.json").write_text(json.dumps(D, indent=1), encoding="utf-8")
for k, v in D.items(): print(k, v)
