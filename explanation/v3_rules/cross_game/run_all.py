"""Run/resume complete directed matrices. --out is the E4 results root."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
from games import ALL, GAMES, simulate
from protocol import KS, exact

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper/data_summaries/20261204_rules_games/E4_cross_game"
FULL = ROOT / "results/E4"
VERSION = 1
SEED = 20261204


def cell_path(root, game, i, j):
    return Path(root) / game / "cells" / f"{i}__{j}.npz"


def metadata(game, i, j, reps, seed, width):
    return dict(version=VERSION, game=game, i=i, j=j, reps=reps, seed=seed,
                width=width if game == "connect4" else None,
                policies=list(ALL[game][1]))


def run_cell(job):
    root, game, i, j, reps, seed, width = job
    path = cell_path(root, game, i, j)
    meta = metadata(game, i, j, reps, seed, width)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data["meta"])) != meta:
                raise ValueError(f"Different run settings in {path}; select a separate --out.")
        return
    start = time.process_time()
    result = simulate(game, i, j, reps, seed, width)
    if not reps:
        rank, raw, seconds, dial = exact(result)
        result.update(rank=rank, raw=raw, seconds=seconds, dial=[dial[k] for k in KS])
    result.update(cpu_seconds=time.process_time()-start, meta=json.dumps(meta))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
        temp_path = Path(tmp.name)
        try:
            np.savez_compressed(tmp, **result)
        except BaseException:
            tmp.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", choices=["all", *ALL], default="all")
    p.add_argument("--out", type=Path, default=FULL)
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--n-rep", type=int, help="simulation override; exact Kuhn is unaffected")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--width", type=int, choices=(5, 6), default=5)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if min(args.procs, args.bootstrap, args.n_rep or 1) < 1 or args.n_rep == 0:
        p.error("rep, procs and bootstrap must be positive")
    games = list(GAMES) if args.game == "all" else [args.game]
    report = args.report or (PAPER if args.n_rep is None and args.game == "all" else args.out / "report")
    jobs = []
    for game in games:
        _, names, full = ALL[game]
        reps = (args.n_rep or full) if full else 0
        jobs.extend((args.out, game, i, j, reps, args.seed, args.width)
                    for i in range(len(names)) for j in range(len(names)))
    if args.procs == 1:
        for job in jobs:
            run_cell(job)
    else:
        with mp.Pool(args.procs) as pool:
            for _ in pool.imap_unordered(run_cell, jobs):
                pass
    from analyze_e4 import report_games
    report_games(args.out, report, games, args.bootstrap)


if __name__ == "__main__":
    main()
