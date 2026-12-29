"""v9 acceptance on a smoke run directory: rank records consistent with the configured utility (spec 3.3)."""
import json, sys
from pathlib import Path
import numpy as np

run = Path(sys.argv[1])
cfg = json.loads((run / "run_meta.json").read_text())["config"]
u = np.asarray(cfg["utility"], float)
f = sorted((run / "branch_ranks").glob("it*.npz"))[0]
z = np.load(f)
rank, q, cand, p = z["rank"], z["q"], z["cand"], z["p"]
ok = (cand >= 0) & np.isfinite(q)
print(f, "positions", len(cand), "valid cands", int(ok.sum()), "utility", np.round(u, 4).tolist(), "saved", np.round(z["utility"], 4).tolist())
assert np.allclose(z["utility"], u)
s = np.isclose(rank[ok].sum(-1), 1.0, atol=1e-4).mean()
print("rank distributions sum to 1:", s)
# hand computation for 100 roots: Q(c) = rank(c)·u, baseline = Σ pn(c) Q(c), A = Q − baseline (branch_targets)
rng = np.random.default_rng(0)
roots = rng.choice(np.flatnonzero(ok.sum(1) >= 2), size=min(100, int((ok.sum(1) >= 2).sum())), replace=False)
err = []
for j in roots:
    v = ok[j]
    qh = rank[j] @ u
    pn = np.where(v, p[j], 0) / np.where(v, p[j], 0).sum()
    a_hand = np.where(v, qh - (pn * np.where(v, qh, 0)).sum(), 0)
    a_prog = np.where(v, q[j] - (pn * np.where(v, q[j], 0)).sum(), 0)
    err.append(np.abs(a_hand - a_prog).max())
print("100 roots: max |A_hand - A_program| =", float(np.max(err)))
assert s > 0.999 and np.max(err) < 1e-5, "acceptance failed"
print("ACCEPT")
