"""核对正文第二、三段的续打数字，两批分开算。只读归档。用法（仓库根目录）: python reproduction/figures/partB/review/check_walls.py"""
import io, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[3] / "reproduction/analysis"))
from recheck import records  # noqa: E402
R, keep = defaultdict(list), defaultdict(list); rng = np.random.default_rng(20261223)
for f, data in records("4080/rollouts", lambda s: "/diagnosis/data/chunk_" in s or "/headroom/test/chunk_" in s):
    k = "main K=2" if "/diagnosis/" in f else "small K=4"
    with np.load(io.BytesIO(data)) as z:
        u = z["u"][~z["control"].astype(bool), :2].astype(float)
    a, b = u[:, 0], u[:, 1]; d = a - b; r = np.roll(b, -1, 1)
    # 首选与次选各用不同牌山时，差值方差为两招组内方差之和；真实差距方差用两副牌山差值的协方差估计
    R[k].append([len(u), (a == b).mean(1).sum(), (a == r).mean(1).sum(), (a.var(1, ddof=1) + b.var(1, ddof=1)).sum() / 2,
                 d.var(1, ddof=1).sum(), (d[:, 0] * d[:, 1]).sum(), d.mean(1).sum()])
    keep[k].append(u[rng.choice(len(u), 40, replace=False)])
for k, v in R.items():
    x = np.array(v); t = x.sum(0)
    def stat(t): n = t[0]; return np.array([t[1] / n, t[2] / n, (t[3] / n) ** .5, (t[4] / n) ** .5, 1 - t[4] / t[3] / 2, max(t[5] / n - (t[6] / n) ** 2, 0) ** .5])
    print(k, "chunks", len(x), "positions", int(t[0]))
    s = stat(t)
    if len(x) > 5:
        w = np.random.default_rng(1).multinomial(len(x), np.full(len(x), 1 / len(x)), size=2000) @ x
        q = np.quantile([stat(y) for y in w], [.025, .975], axis=0)
    else: q = np.full((2, 6), np.nan)
    for n, *y in zip(("identical same", "identical other", "sd one result", "sd same-wall diff", "variance removed", "sd true gap"), s, *q): print("  %-18s %.4f [%.4f, %.4f]" % (n, *y))
np.savez_compressed(OUT / "walls.npz", **{("main" if "2" in k else "small"): np.concatenate(v) for k, v in keep.items()})
