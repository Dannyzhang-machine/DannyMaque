"""G2 driver: run E4-protocol cells for the original kuhn4/pig4 (reproduction)
and the single-rule variants, then summarize each game with analyze_e4's
estimator (same kappa / interaction share / probit / k merging) without the
mahjong reference rows."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from analyze_e4 import summarize
from games import ALL
from run_all import SEED, cell_path, run_cell
from shared_stats import load_common


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", nargs="+", required=True, choices=list(ALL))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--compare", type=Path, help="E4 cell root: assert identical cells for games present there")
    a = p.parse_args()
    jobs = []
    for game in a.games:
        _, names, reps = ALL[game]
        jobs += [(a.out, game, i, j, reps, SEED, 5) for i in range(len(names)) for j in range(len(names))]
    with mp.Pool(a.procs) as pool:
        for _ in pool.imap_unordered(run_cell, jobs):
            pass
    if a.compare:
        for game in a.games:
            n = len(ALL[game][1])
            if not cell_path(a.compare, game, 0, 0).exists():
                continue
            for i in range(n):
                for j in range(n):
                    with np.load(cell_path(a.out, game, i, j)) as x, np.load(cell_path(a.compare, game, i, j)) as y:
                        for key in x.files:
                            if key != "cpu_seconds":
                                np.testing.assert_array_equal(x[key], y[key], err_msg=f"{game} {i},{j} {key}")
            print(f"{game}: all {n*n} cells identical to {a.compare}", flush=True)
    common = load_common()
    a.report.mkdir(parents=True, exist_ok=True)
    for game in a.games:
        row = summarize(a.out, game, common, a.bootstrap)
        (a.report / f"{game}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        dial = {k: (d["linear"], d["probit"]) for k, d in row["dial"].items()}
        print(game, "interaction", row["rank"]["interaction_share"], "ci", row["rank"].get("interaction_share_ci95"),
              "raw", row["raw_standardized"]["interaction_share"], "dial", dial, flush=True)


if __name__ == "__main__":
    main()
