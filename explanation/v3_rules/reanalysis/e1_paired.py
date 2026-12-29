"""E1 follow-up: paired wall-bootstrap test of each scoring rule against sym_rank.

Same walls, same bootstrap weights for every rule, so differences in interaction share and in
noise-corrected kappa (standardized units) are paired. Output: E1_scoring/paired_vs_sym.json.
Usage: python e1_paired.py
"""
import json

from d1_data import N_WALLS, kappa, np, read_d1, subsets
from e1_scoring import utilities
from reporting import output_dir


def stats(m, b, idx):
    y, res, _ = kappa._components(m, idx)
    by, bres, _ = kappa._components(b, idx)
    _, nres, _ = kappa._components(b - m, idx)
    noise = np.mean(np.mean(nres**2, axis=-1))
    share, bshare = kappa._share(y, res), kappa._share(by, bres)
    nc = np.sqrt(max(np.mean(res**2) - noise, 0))
    bnc = np.sqrt(np.clip(np.mean(bres**2, axis=-1) - noise, 0, None))
    return float(share), bshare, float(nc), bnc


names, data = read_d1()
groups = subsets(names)
w = kappa.wall_weights(N_WALLS)
per = {}
for label, u in utilities(data):
    focus = u.diagonal(axis1=-2, axis2=-1) - u.mean(axis=-1)
    sigma = focus[~np.eye(len(names), dtype=bool)].std()
    per[label] = kappa.wall_matrices(focus.mean(axis=-1) / sigma, w)
out = {}
for g in ("nonrandom9", "all10"):
    idx = groups[g]
    base = stats(*per["sym_rank"], idx)
    out[g] = {}
    for label, (m, b) in per.items():
        s = stats(m, b, idx)
        dshare, dnc = s[1] - base[1], s[3] - base[3]
        out[g][label] = dict(
            share=s[0], share_ci95=np.quantile(s[1], [.025, .975]).tolist(),
            nc_kappa_std=s[2], nc_kappa_ci95=np.quantile(s[3], [.025, .975]).tolist(),
            d_share_vs_sym=s[0] - base[0], d_share_ci95=np.quantile(dshare, [.025, .975]).tolist(),
            p_share_le_sym=float(np.mean(dshare <= 0)),
            d_nc_vs_sym=s[2] - base[2], d_nc_ci95=np.quantile(dnc, [.025, .975]).tolist(),
            p_nc_le_sym=float(np.mean(dnc <= 0)))
path = output_dir("E1_scoring") / "paired_vs_sym.json"
path.write_text(json.dumps(out, indent=1))
for label, r in out["nonrandom9"].items():
    print(f"{label:13s} share {r['share']:.4f} d {r['d_share_vs_sym']:+.4f} {np.round(r['d_share_ci95'],4)} "
          f"p<=0 {r['p_share_le_sym']:.3f} | ncK {r['nc_kappa_std']:.4f} d {r['d_nc_vs_sym']:+.4f} "
          f"{np.round(r['d_nc_ci95'],4)} p<=0 {r['p_nc_le_sym']:.3f}")
