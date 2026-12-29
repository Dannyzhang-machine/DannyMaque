"""Layer-3 Kuhn4 Honest-Betting Best-Response Re-Optimization (completing G2b).

G2b ran exact BR re-optimization on Kuhn4 uniform-fee variants (honest=False),
but did NOT run BR re-optimization on Kuhn4 honest-betting (honest=True, only cards 3,4
may bet). Here we apply the exact same G2b protocol to honest=True (and contrast with
honest=False fee=0 on the identical solver), plus report eps_max, G_max, G_mean, and
delta_sig before and after re-optimization.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import g2b_br  # noqa: E402
import games  # noqa: E402
import kuhn  # noqa: E402
from analyze_e4 import summarize  # noqa: E402
from run_all import SEED, run_cell  # noqa: E402
from shared_stats import load_common  # noqa: E402


def matrix_regret_stats(mat):
    M = np.asarray(mat, dtype=np.float64)
    n = M.shape[0]
    # Exact max mixed second difference over all 4-tuples (i, i', j, j')
    eps_max = 0.0
    for i in range(n):
        for ip in range(n):
            for j in range(n):
                for jp in range(n):
                    val = abs((M[ip, jp] - M[i, jp]) - (M[ip, j] - M[i, j]))
                    if val > eps_max:
                        eps_max = val
    # Strategic dependence G(j, j') = max_i M[i, j'] - M[b(j), j']
    br = [int(np.argmax(M[:, j])) for j in range(n)]
    gs = []
    for j in range(n):
        for jp in range(n):
            if j != jp:
                gs.append(float(M[br[jp], jp] - M[br[j], jp]))
    g_max = max(gs) if gs else 0.0
    g_mean = float(np.mean(gs)) if gs else 0.0
    assert g_max <= eps_max + 1e-12, f"G_max={g_max} > eps_max={eps_max}"
    return dict(eps_max=float(eps_max), G_max=float(g_max), G_mean=float(g_mean))


def signal_delta_kuhn(honest):
    """Exact max TV of bet probability given card c in 0..4 across all 7 policies (seat 0)."""
    betas = []
    for s in range(len(kuhn.NAMES4)):
        b, _ = kuhn.probabilities(4, s, 0)
        b = np.asarray(b, dtype=np.float64).copy()
        if honest:
            b[:3] = 0.0
        betas.append(b)
    betas = np.stack(betas, axis=0)  # (7, 5)
    # Binary signal (bet vs check): TV = |b_i(c) - b_j(c)|
    delta_sig = float((betas.max(axis=0) - betas.min(axis=0)).max())
    # Also P(card >= 3 | bet) range across policies that ever bet
    p_strong = []
    for s in range(len(kuhn.NAMES4)):
        tot = betas[s].sum()
        if tot > 1e-12:
            p_strong.append(float(betas[s, 3:].sum() / tot))
    post_spread = float(max(p_strong) - min(p_strong)) if len(p_strong) >= 2 else 0.0
    return dict(delta_sig=delta_sig, posterior_strong_spread=post_spread)


def eval_variant(name, honest, fee, objective, reopt, common, tmpdir):
    g2b_br.PARAMS.clear()
    sol = None
    if reopt:
        sol = g2b_br.solve(fee, honest, objective)
    games.ALL[name] = (4, kuhn.NAMES4, 0)
    games.KUHN_VARIANTS[name] = dict(honest=honest, fee=fee)
    for i, j in product(range(len(kuhn.NAMES4)), repeat=2):
        run_cell((tmpdir, name, i, j, 0, SEED, 5))
    row = summarize(tmpdir, name, common, 10000)
    row["rank"].update(matrix_regret_stats(row["rank"]["matrix"]))
    row["raw_standardized"].update(matrix_regret_stats(row["raw_standardized"]["matrix"]))
    row["signal"] = signal_delta_kuhn(honest)
    if sol is not None:
        row["best_response"] = dict(
            objective=objective, honest=honest, fee=fee,
            params={kuhn.NAMES4[s]: dict(bluff=g2b_br.PARAMS[s][0], call_at=g2b_br.PARAMS[s][1],
                                         value_bet_at=g2b_br.PARAMETRIC[s]) for s in g2b_br.PARAMETRIC},
            converged=sol["converged"], rounds=sol["rounds"],
        )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    common = load_common()
    args.report.mkdir(parents=True, exist_ok=True)
    rows = {}
    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        specs = [
            ("kuhn4_orig_fixed",       False, 0.0, "rank",  False),
            ("kuhn4_honest_fixed",     True,  0.0, "rank",  False),
            ("kuhn4_orig_br_rank",     False, 0.0, "rank",  True),
            ("kuhn4_honest_br_rank",   True,  0.0, "rank",  True),
            ("kuhn4_orig_br_chips",    False, 0.0, "chips", True),
            ("kuhn4_honest_br_chips",  True,  0.0, "chips", True),
        ]
        for name, honest, fee, obj, reopt in specs:
            rows[name] = eval_variant(name, honest, fee, obj, reopt, common, tmpdir)
            r = rows[name]["rank"]
            sig = rows[name]["signal"]
            print(f"[{name}] share={r['interaction_share']:.4f} kappa_rms={r['kappa_rms']:.4f} "
                  f"hodge={r['hodge_cycle_share']:.4f} eps_max={r['eps_max']:.4f} "
                  f"G_max={r['G_max']:.4f} delta_sig={sig['delta_sig']:.3f} "
                  f"post_spread={sig['posterior_strong_spread']:.3f}", flush=True)

    (args.report / "kuhn_honest_br_summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Layer-3 Kuhn4 Honest-Betting Best-Response Re-Optimization",
        "",
        "Exact enumeration under the G2b protocol (`honest=True` vs `honest=False`, `fee=0`), completing G2b.",
        "",
        "| Variant | Re-opt | Obj | Delta sig | Post spread | Interaction share | Kappa RMS | Hodge | Eps max | G max | G mean | Probit k=64 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        r = row["rank"]
        sig = row["signal"]
        reopt = "BR" if "best_response" in row else "fixed"
        obj = row["best_response"]["objective"] if "best_response" in row else "—"
        p64 = row["dial"]["64"]["probit"]
        lines.append(
            f"| `{name}` | {reopt} | {obj} | {sig['delta_sig']:.3f} | {sig['posterior_strong_spread']:.3f} | "
            f"**{r['interaction_share']:.4f}** | **{r['kappa_rms']:.4f}** | {r['hodge_cycle_share']:.4f} | "
            f"{r['eps_max']:.4f} | **{r['G_max']:.4f}** | {r['G_mean']:.4f} | {p64:.4f} |"
        )
    (args.report / "kuhn_honest_br_README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
