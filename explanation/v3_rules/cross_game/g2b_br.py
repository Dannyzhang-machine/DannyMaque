"""G2b: Kuhn4 bet fee with styles re-optimised for each fee.

G2's fee variant kept every style's parameters fixed, so the fee only taxed
betting styles. Here the two parametric styles (selective: value bet with 4,
balanced_bluff: value bet with 3 or 4) re-choose their free parameters, the
bluff frequency b of the cards below their value threshold (grid 0..1 step
0.01) and the call threshold t (call with card >= t, t in 0..5), as an exact
best response against the rest of the pool in the fee game, iterated to a
fixed point. The five caricatures (maniac, tight, station, timid, uniform) are
defined by their behaviour and stay fixed. The best-response objective is the
k=1 seat-averaged rank advantage (primary) or the seat-averaged net chips
(--objective chips, sensitivity). Statistics are the E4/G2 ones (analyze_e4
summarize, exact Kuhn, k=1/4/16/64).
"""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

import kuhn
import games
from analyze_e4 import summarize
from run_all import SEED, run_cell
from shared_stats import load_common

N = 4
PARAMETRIC = {0: 4, 1: 3}  # style -> value-bet threshold (fixed identity)
ORIGINAL = kuhn.probabilities
PARAMS = {}  # style -> (bluff, call_at), consulted by the patched probabilities


def patched(n, style, seat):
    if n == N and style in PARAMS:
        bluff, call_at = PARAMS[style]
        card = np.arange(n + 1)
        return np.where(card >= PARAMETRIC[style], 1., bluff), (card >= call_at).astype(float)
    return ORIGINAL(n, style, seat)


kuhn.probabilities = patched


def focal_value(i, j, fee, honest, objective):
    cell = kuhn.exact_cell(N, i, j, honest=honest, fee=fee)
    chips, mass = cell["chips"], cell["mass"]
    total = 0.
    for f in range(N):
        if objective == "rank":
            v = 0.5 * np.sign(chips[:, f:f+1] - chips).sum(1)
        else:
            v = chips[:, f] - chips.mean(1)
        total += mass[f] @ v
    return total / N


def best_response(style, fee, honest, objective):
    others = [j for j in range(len(kuhn.NAMES4)) if j != style]
    best = None
    keep = PARAMS[style]
    for call_at, b in product(range(N + 2), np.round(np.arange(0, 1.0001, 0.01), 2)):
        PARAMS[style] = (float(b), call_at)
        val = np.mean([focal_value(style, j, fee, honest, objective) for j in others])
        if best is None or val > best[0] + 1e-12:
            best = (val, float(b), call_at)
    PARAMS[style] = keep
    return best


def solve(fee, honest, objective, rounds=20):
    PARAMS.clear()
    PARAMS.update({0: (0.05, 3), 1: (0.22, 3)})  # E4 values as the start
    history = []
    for r in range(rounds):
        changed = False
        for s in PARAMETRIC:
            val, b, t = best_response(s, fee, honest, objective)
            if (b, t) != PARAMS[s]:
                changed = True
            PARAMS[s] = (b, t)
            history.append(dict(round=r, style=kuhn.NAMES4[s], bluff=b, call_at=t, value=val))
        if not changed:
            return dict(converged=True, rounds=r + 1, history=history)
    return dict(converged=False, rounds=rounds, history=history)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fees", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    p.add_argument("--objective", choices=["rank", "chips"], default="rank")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    common = load_common()
    a.report.mkdir(parents=True, exist_ok=True)
    for fee in a.fees:
        sol = solve(fee, False, a.objective)
        name = f"kuhn4br_{a.objective}_fee{fee:g}"
        games.ALL[name] = (N, kuhn.NAMES4, 0)
        games.KUHN_VARIANTS[name] = dict(fee=fee)
        for i, j in product(range(len(kuhn.NAMES4)), repeat=2):
            run_cell((a.out, name, i, j, 0, SEED, 5))
        row = summarize(a.out, name, common, 10000)
        row["best_response"] = dict(objective=a.objective, fee=fee,
                                    params={kuhn.NAMES4[s]: dict(bluff=PARAMS[s][0], call_at=PARAMS[s][1],
                                                                 value_bet_at=PARAMETRIC[s]) for s in PARAMETRIC},
                                    **sol)
        (a.report / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        dial = {k: (round(d["linear"], 4), round(d["probit"], 4)) for k, d in row["dial"].items()}
        print(name, "params", row["best_response"]["params"], "converged", sol["converged"], sol["rounds"],
              "interaction", round(row["rank"]["interaction_share"], 4), "hodge", round(row["rank"]["hodge_cycle_share"], 4),
              "raw", round(row["raw_standardized"]["interaction_share"], 4), "dial", dial, flush=True)


if __name__ == "__main__":
    main()
