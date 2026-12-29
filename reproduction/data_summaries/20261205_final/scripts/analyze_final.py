"""F1 / F2 analysis (docs/design/F_final_12h_spec.md).

Scale: v = 2.5 - mean rank of the focal over the four seat rotations of one wall (as bounds.py / k3.py),
so positive = better than an average seat. kappa estimators come from explanation/v3_rules/common/kappa.py.
"""
import json
from pathlib import Path
import sys

import numpy as np

from layout import (BLOCK, D1_BLOCK, D1_PARTS, F1_WALLS, MORTAL_FAMILY, NAMES, OLD7, PI0_FAMILY, REPORT,
                    RESULTS, SEED, lineups, part, plan)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v3_rules/common"))
import kappa  # noqa: E402

BOOT = 10_000
N = len(NAMES)
IT = NAMES.index("it240")


def focal(a):
    return a[:, np.arange(4), np.arange(4)]


def load(path, start, block):
    with np.load(path, allow_pickle=False) as p:
        if not np.array_equal(p["seeds"], SEED + np.arange(start, start + block)):
            raise ValueError(f"wall ids in {path}")
        return {k: p[k] for k in p.files}


def f1_values():
    """V[i, j, w]: focal i against three j on wall w."""
    V = np.empty((N, N, F1_WALLS))
    for i, a in enumerate(NAMES):
        for j, b in enumerate(NAMES):
            if a in OLD7 and b in OLD7:
                chunks = [focal(load(D1_PARTS / f"{a}__{b}" / f"{s:04d}.npz", s, D1_BLOCK)["ranks"])
                          for s in range(0, F1_WALLS, D1_BLOCK)]
            else:
                chunks = [focal(load(part(("F1", a, b, s)), s, BLOCK)["ranks"])
                          for s in range(0, F1_WALLS, BLOCK)]
            V[i, j] = 2.5 - (np.concatenate(chunks) + 1).mean(1)
    return V


def f2_values(n_lineups, walls):
    """rho[L, k, w]: lineup member k, 2.5 - its mean rank over the 4 cyclic rotations of wall w."""
    ls = lineups()[:n_lineups]
    rho = np.empty((len(ls), 4, walls))
    for li, names in enumerate(ls):
        ranks = []
        for s in range(0, walls, BLOCK):
            p = load(part(("F2", f"L{li:02d}", None, s)), s, BLOCK)
            assert list(p["lineup"]) == names
            order = p["order"]                    # (rotation, seat) -> member
            r = p["ranks"].astype(float) + 1      # (wall, rotation, seat)
            per = np.empty((BLOCK, 4, 4))         # (wall, rotation, member)
            for rot in range(4):
                per[:, rot, order[rot]] = r[:, rot, :]
            ranks.append(per.mean(1))
        rho[li] = 2.5 - np.concatenate(ranks).T
    return ls, rho


def q(x, lo=.025, hi=.975):
    return [float(v) for v in np.quantile(x, [lo, hi])]


def residual_block(res, nres, cells):
    """RMS / max of a residual subset with the centered-bootstrap null, as kappa.summarize."""
    r, n = res[cells], nres[:, cells]
    rms, mx = np.sqrt(np.mean(r**2)), np.max(np.abs(r))
    nrms, nmx = np.sqrt(np.mean(n**2, 1)), np.max(np.abs(n), 1)
    return dict(cells=int(len(cells)), rms=float(rms), max=float(mx),
                p_rms=float(np.mean(nrms >= rms)), p_max=float(np.mean(nmx >= mx)),
                noise_corrected_rms=float(np.sqrt(max(rms**2 - np.mean(nrms**2), 0))))


def main():
    p = plan()
    out = dict(spec="docs/design/F_final_12h_spec.md", scale="v = 2.5 - mean rank (positive = better)",
               names=NAMES, mortal_family=MORTAL_FAMILY, pi0_family=PI0_FAMILY, bootstrap=BOOT,
               plan=p)
    # ---------- F1 ----------
    V = f1_values()
    walls2 = p["f2_walls"] if p["f2_lineups"] else F1_WALLS
    # One wall-level multinomial over the union of walls; F1 uses the renormalised weights of walls 0..199,
    # so F1 and F2 resample the same common walls jointly.
    Wall = kappa.wall_weights(max(walls2, F1_WALLS), BOOT, SEED)
    W1 = Wall[:, :F1_WALLS] / Wall[:, :F1_WALLS].sum(1, keepdims=True)
    M = V.mean(2)
    B = np.einsum("bw,ijw->bij", W1, V)
    idx = np.arange(N)
    s10 = kappa.summarize(M, B, idx)
    s7 = kappa.summarize(M, B, [NAMES.index(x) for x in OLD7])
    rating = np.asarray(s10["rating"])
    out["F1"] = dict(games_new=int(48 * F1_WALLS * 4 + 3 * F1_WALLS), matrix=M.tolist(),
                     cell_se=np.sqrt(V.var(2, ddof=1) / F1_WALLS).tolist(),
                     strong10=s10, strong7_consistency_check=s7,
                     rating=dict(zip(NAMES, rating.tolist())))
    # residuals for cross-family cells
    i, j, pinv, h = kappa._design(N)
    y = M[i, j]
    res = y - h @ y
    nres = (B - M)[:, i, j]
    nres = nres - nres @ h.T
    fam = np.array([n in MORTAL_FAMILY for n in NAMES])
    cross = np.where(fam[i] != fam[j])[0]
    within_pi0 = np.where(~fam[i] & ~fam[j])[0]
    within_m = np.where(fam[i] & fam[j])[0]
    out["F1"]["family_residuals"] = dict(
        cross_family=residual_block(res, nres, cross),
        within_pi0_family=residual_block(res, nres, within_pi0),
        within_mortal_family=residual_block(res, nres, within_m),
        largest_cross=[dict(focal=NAMES[i[c]], opponent=NAMES[j[c]], residual=float(res[c]),
                            value=float(y[c])) for c in cross[np.argsort(-np.abs(res[cross]))[:6]]])
    rm = np.zeros((N, N)); rm[i, j] = res; out["F1"]["residual_matrix"] = rm.tolist()
    # it240 worst row: it240 as focal against three copies of each opponent
    opp = [k for k in range(N) if k != IT]
    row, brow = M[IT, opp], B[:, IT, opp]
    w = int(np.argmin(row))
    out["F1"]["it240_row"] = dict(
        values={NAMES[k]: float(M[IT, k]) for k in opp},
        ci95={NAMES[k]: q(B[:, IT, k]) for k in opp},
        worst_opponent=NAMES[opp[w]], worst_value=float(row[w]), worst_value_ci95=q(brow[:, w]),
        worst_expected_rank=float(2.5 - row[w]),
        min_over_row_boot_ci95=q(brow.min(1)))
    # it240 column: a deviator alone against three it240
    col, bcol = M[opp, IT], B[:, opp, IT]
    d = int(np.argmax(col))
    out["F1"]["it240_column_deviation"] = dict(
        values={NAMES[k]: float(M[k, IT]) for k in opp},
        ci95={NAMES[k]: q(B[:, k, IT]) for k in opp},
        best_deviator=NAMES[opp[d]], max_gain=float(col[d]),
        max_gain_upper95=float(np.quantile(bcol.max(1), .975)),
        max_gain_upper95_new3=float(np.quantile(B[:, [NAMES.index(x) for x in ("m298k", "m582500", "MortalC")], IT].max(1), .975)))
    # ---------- F2 ----------
    if p["f2_lineups"]:
        ls, rho = f2_values(p["f2_lineups"], p["f2_walls"])
        W2 = Wall[:, :p["f2_walls"]]
        ix = np.array([[NAMES.index(n) for n in L] for L in ls])
        obs = rho.mean(2)                                    # (L, 4)
        brho = np.einsum("bw,lkw->blk", W2, rho)             # (boot, L, 4)
        # predictions from the F1 strong10 rating, refitted on every bootstrap draw (same walls)
        brating = B[:, i, j] @ pinv.T                                # (boot, N)

        def predict(r):
            s = r[..., ix]                                   # (..., L, 4)
            return s - (s.sum(-1, keepdims=True) - s) / 3

        pred, bpred = predict(rating), predict(brating)
        e, be = obs - pred, brho - bpred
        ne = be - e                                          # centered: null of zero interaction
        rms, mx = np.sqrt(np.mean(e**2)), np.abs(e).max()
        nrms, nmx = np.sqrt(np.mean(ne**2, (1, 2))), np.abs(ne).max((1, 2))
        brms = np.sqrt(np.mean(be**2, (1, 2)))
        noise = np.mean(nrms**2)
        withit = [k for k, L in enumerate(ls) if "it240" in L]
        pos = np.array([L.index("it240") for L in ls if "it240" in L])
        it_obs = obs[withit, pos]
        it_b = brho[:, withit, pos]
        wl = int(np.argmin(it_obs))
        out["F2"] = dict(
            lineups=len(ls), walls=p["f2_walls"], games=int(len(ls) * p["f2_walls"] * 4),
            per_lineup=[dict(lineup=L, observed=obs[k].tolist(), predicted=pred[k].tolist(),
                             residual=e[k].tolist(), observed_ci95=[q(brho[:, k, m]) for m in range(4)])
                        for k, L in enumerate(ls)],
            residual_rms=float(rms), residual_max=float(mx),
            p_rms=float(np.mean(nrms >= rms)), p_max=float(np.mean(nmx >= mx)),
            null_rms_median=float(np.median(nrms)), null_max_median=float(np.median(nmx)),
            noise_corrected_rms=float(np.sqrt(max(rms**2 - noise, 0))),
            nc_rms_upper95=float(np.quantile(np.sqrt(np.clip(brms**2 - noise, 0, None)), .975)),
            boot_residual_max_upper95=float(np.quantile(np.abs(be).max((1, 2)), .975)),
            by_group={g: dict(rms=float(np.sqrt(np.mean(e[s]**2))), max=float(np.abs(e[s]).max()))
                      for g, s in (("with_it240", withit),
                                   ("without_it240", [k for k in range(len(ls)) if k not in withit]))},
            it240=dict(lineups=len(withit), rho=it_obs.tolist(), mean_rho=float(it_obs.mean()),
                       mean_rho_ci95=q(it_b.mean(1)), worst_rho=float(it_obs[wl]),
                       worst_lineup=ls[withit[wl]], worst_rho_ci95=q(it_b[:, wl]),
                       worst_expected_rank=float(2.5 - it_obs[wl]),
                       min_over_lineups_boot_ci95=q(it_b.min(1)),
                       secdef_upper95=float(max(0., -np.quantile(it_b.min(1), .025))),
                       secdef_upper95_worst_lineup=float(max(0., -np.quantile(it_b[:, wl], .025))),
                       below_2p5_significant=[ls[withit[k]] for k in range(len(withit))
                                              if np.quantile(it_b[:, k], .975) < 0]))
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    np.savez_compressed(REPORT / "F1_matrix_boot.npz", names=np.asarray(NAMES), V=V, M=M)
    print(json.dumps({k: v for k, v in out["F1"].items() if k in ("strong10", "family_residuals", "it240_row",
                                                                   "it240_column_deviation")}, indent=1)[:6000])
    if "F2" in out:
        print(json.dumps({k: v for k, v in out["F2"].items() if k != "per_lineup"}, indent=1))


if __name__ == "__main__":
    main()
