"""E6a: inverse-probability-weighted critical-band share (fixes the ⚠ item in data_summaries/README.md).

Input: explanation/runs/fix_4080/exp3_branches/*.json (768 sampled decision roots, each with its exact
inclusion probability from decisions.py `sample`). Hajek estimator sum(w*1[band])/sum(w), w = 1/inclusion;
95% CI by bootstrap over seed blocks (a seed = one hanchan, the sampling unit).
Usage: python e6a_band_ipw.py <exp3_branches dir> <out.json>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = [r for f in sorted(src.glob("*.json")) for r in json.loads(f.read_text())]
seeds = sorted({r["seed"] for r in rows})
sid = {s: k for k, s in enumerate(seeds)}
bands = ("below", "inside", "above")
w = np.array([1.0 / max(r["inclusion"], 1e-6) for r in rows])
y = np.array([[r["band"] == b for b in bands] for r in rows], float)
g = np.array([sid[r["seed"]] for r in rows])


def share(idx):
    ww = w[idx]
    return (ww[:, None] * y[idx]).sum(0) / ww.sum()


by_seed = defaultdict(list)
for k, s in enumerate(g):
    by_seed[s].append(k)
blocks = [np.array(v) for v in by_seed.values()]
rng = np.random.default_rng(20261204)
boot = np.array([share(np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]))
                 for _ in range(10000)])
res = dict(
    n_roots=len(rows), n_seed_blocks=len(blocks),
    unweighted={b: float(v) for b, v in zip(bands, y.mean(0))},
    ipw_hajek={b: float(v) for b, v in zip(bands, share(np.arange(len(rows))))},
    ipw_ci95={b: [float(x) for x in np.quantile(boot[:, k], [.025, .975])] for k, b in enumerate(bands)},
    ess=float(w.sum() ** 2 / (w ** 2).sum()),
    note="Hajek IPW with w=1/inclusion; seed-block bootstrap B=10000.",
)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
