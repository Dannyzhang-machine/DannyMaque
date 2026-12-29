"""取 b 的改招去向和 c 的同牌山矩阵，写成 flow.npz。只读归档。用法（仓库根目录）: python reproduction/figures/partB/review/collect_flow.py"""
import io, sys
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[3] / "reproduction/analysis"))
from recheck import records  # noqa: E402

U, P, q, dec = [], [], None, {}
names = ("v2_it250", "v2_it500", "v2_it750", "rl_v2_final")
for f, data in records("3090/decisions-and-results", lambda s: "/campaign/probe/decisions/chunk_" in s or "/probe/rollout/part_" in s or s.endswith("/probe/rollout_positions.npz")):
    with np.load(io.BytesIO(data)) as z:
        if "part_" in f: U.append(z["u"]); P.append(z["pos"])
        elif f.endswith("rollout_positions.npz"): q = {k: z[k] for k in z.files}
        else:
            top = [z["lp_" + n].argmax(1).astype(np.int16) if np.isfinite(z["lp_" + n]).all() else np.where(np.isfinite(z["lp_" + n]), z["lp_" + n], -np.inf).argmax(1).astype(np.int16) for n in names]
            l = np.where(np.isfinite(z["lp_rl_v1"]), z["lp_rl_v1"], -np.inf).astype(np.float32)
            o = np.argpartition(l, -2, axis=1)[:, -2:]; v = np.take_along_axis(l, o, 1); s = np.argsort(-v, 1)
            dec[f] = (np.array(top), z["mask"].sum(1) >= 2, np.take_along_axis(o, s, 1).astype(np.int16), np.exp(np.take_along_axis(v, s, 1)[:, 1]))
D = [dec[k] for k in sorted(dec)]
top = np.concatenate([d[0] for d in D], 1); multi = np.concatenate([d[1] for d in D]); two = np.concatenate([d[2] for d in D]); p2 = np.concatenate([d[3] for d in D])
a, b, c, d = top[:, multi]
m = a != b; st = lambda x: np.where(x == a, 0, np.where(x == b, 1, 2))[m]      # 0 原来那招，1 新招，2 第三种
T = np.zeros((3, 3), int); np.add.at(T, (st(c), st(d)), 1)
print("changed 250->500", m.sum(), "state at 750 (rows) x 1000 (cols)\n", T, "\nshare 750", T.sum(1) / m.sum(), "share 1000", T.sum(0) / m.sum())
U, P = np.concatenate(U).astype(float), np.concatenate(P)
row = q["row"][P]; cand = q["cand"][P]
assert multi[row].all()
i1 = (cand == two[row, :1]); i2 = (cand == two[row, 1:])
ok = i1.any(1) & i2.any(1) & (p2[row] >= .05) & (two[row] < 37).all(1)
k = np.flatnonzero(ok); x = U[k, i1[k].argmax(1)]; y = U[k, i2[k].argmax(1)]
fin = np.isfinite(x).all(1) & np.isfinite(y).all(1); x, y, k = x[fin], y[fin], k[fin]
print("positions", len(x), "contested", q["contested"][P][k].mean(), "ties same wall", (x == y).mean(), "sd first", x.std(1, ddof=1).mean(), "sd diff", (x - y).std(1, ddof=1).mean())
np.savez_compressed(OUT / "flow.npz", T=T, first=x, second=y, contested=q["contested"][P][k])
