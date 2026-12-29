"""和麻将同一把尺子：五种认真打的对手互相坐桌，成绩里实力分解释不了、只属于这一桌的部分有多少名。口径同 v17 的 mahjong_scale.py 和 D 循环赛的 i_width_lines.py。
用法: python table_part.py 第几个 共几个 规则名...，写 table_part/*.json"""
import itertools, json, os, sys, time
import numpy as np, torch
from prepare_boxes import B, HERE, KINDS, P, TH, Hidden, rk
out = HERE / "table_part"; out.mkdir(exist_ok=True); K = 5
for kind, p in [(k, p) for k in sys.argv[3:] for p in P][int(sys.argv[1])::int(sys.argv[2])]:
    f = out / f"{kind}_{p:g}.json"; t0 = time.time()
    if f.exists(): continue
    view, rule = KINDS[kind]; s = Hidden(rule(p) if p else B, view); bank, ex = s.equilibria(TH); tb = [(i, *t) for i in range(K) for t in itertools.permutations([j for j in range(K) if j != i], 3)]
    V = np.concatenate([rk(s.value(bank, tb[z:z + 40], batch=40)) for z in range(0, len(tb), 40)])[:, 0]; ij = [(i, j) for i in range(K) for j in range(K) if i != j]; y = np.array([V[[a for a, t in enumerate(tb) if t[0] == i and j in t[1:]]].mean() for i, j in ij])
    D = np.zeros((len(ij), 2 * K)); D[range(len(ij)), [i for i, _ in ij]] = 1; D[range(len(ij)), [K + j for _, j in ij]] = 1; c = np.linalg.pinv(D) @ y; e = y - D @ c
    json.dump(dict(kind=kind, p=p, sd=float((e @ e / (len(ij) - 2 * K + 1)) ** .5), span=float(np.ptp(c[:K])), ex=float(ex.max())), open(f, "w")); print(kind, p, open(f).read(), f"{time.time() - t0:.0f}s", flush=True)
