"""Verify bit-exact parity between the GPU SP branch service (`tournament/sp_batch`) and CPU `KyokuSim`.

Usage (from train/):
    python scripts/check_branch_service.py --stage new --out runs/check
    python scripts/check_branch_service.py --stage old --out runs/check
    python scripts/check_branch_service.py --stage compare --out runs/check

Runs `new` and `old` in separate processes because the private sp_batch extension and
standalone libriichi extension cannot coexist in one Python interpreter.
"""
import argparse
import gzip
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

TRAIN_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAIN_DIR.parent
DEFAULT_INIT = [
    REPO_ROOT / "models/policy/rl_it240_20261124.pt",
    REPO_ROOT / "models/policy/pool_r35_20261225/S3.pt",
    REPO_ROOT / "models/policy/pool_r35_20261225/J3.pt",
    REPO_ROOT / "models/policy/pool_r35_20261225/AVG.pt",
    REPO_ROOT / "models/policy/pool_r35_20261225/J3R.pt",
    REPO_ROOT / "models/policy/pool_r35_20261225/S3R.pt",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=("new", "old", "compare"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--positions", type=int, default=200)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--checkpoints", type=Path, nargs=6, default=DEFAULT_INIT,
                    help="6 policy checkpoints: [learner_init, 5 pool policies]")
    a = ap.parse_args()
    sys.path.insert(0, str(TRAIN_DIR))
    a.out.mkdir(parents=True, exist_ok=True)
    init_paths = [Path(p).resolve() for p in a.checkpoints]

    if a.stage == "new":
        from mjselfplay.branch_service import child_environment, refresh
        from mjselfplay.table_pool import DEFAULT_POOL, table_for, triples

        child_environment(DEFAULT_POOL, TRAIN_DIR)
        sys.path.insert(0, str((TRAIN_DIR / DEFAULT_POOL["service"]).resolve()))
        import torch
        from arena import FrozenArena

        ar = FrozenArena([f"policy:{p}" for p in init_paths] + [f"policy:{init_paths[2]}"], 0)
        ar.start_service(workers=4)
        state = torch.load(init_paths[2], map_location="cpu", weights_only=False)["model"]
        tri = triples(5, 125, random.Random(3))[:16]
        seats = [list(table_for(r, t)) for t in tri for r in range(4)]
        seeds = [(990_000_000 + i, 7) for i in range(16) for _ in range(4)]
        logs = a.out / "logs"
        table = ar.native.arena.Table(log_dir=str(logs))
        names = [f"{i}.json.gz" for i in range(64)]
        table.play(ar.engines, seats, seeds, names)
        rng = np.random.default_rng(5)
        hands, pos = [], []
        for g in rng.permutation(64):
            with gzip.open(logs / names[g], "rt", encoding="utf-8") as fh:
                lines = [x for x in fh.read().split("\n") if x.strip()]
            st = ar.native.state.PlayerState(int(g) % 4)
            at = [i for i, x in enumerate(lines) if st.update(x).can_act]
            for e in rng.choice(at, min(len(at), a.positions // 64 + 1), False):
                s = int(e)
                while '"start_kyoku"' not in lines[s]:
                    s -= 1
                pos.append((len(hands), int(e) - s, int(g) % 4))
                hands.append((int(g), lines[s:int(e) + 1]))
        cache = ar.prepare_branches([h for _, h in hands], pos)
        before = ar.root_policy(cache, 0)[1]
        refresh(ar.engines[0], state)
        _, after, mask = ar.root_policy(cache, 0)
        ref = ar.root_policy(cache, 6)[1]
        ok = mask.astype(bool)
        print("changed_after_refresh:", bool((before[ok] != after[ok]).any()),
              "exact_match_direct_load:", np.array_equal(after[ok], ref[ok]),
              "max_diff:", float(np.abs(after[ok] - ref[ok]).max()))
        jobs = []
        for n in range(len(pos)):
            acts = np.argsort(-np.where(ok[n], after[n], -np.inf))[:min(2, ok[n].sum())]
            jobs += [(n, int(x), 10_000 * n + v, seats[hands[n][0]]) for x in acts for v in range(a.k)]
        ar.run_branches(cache, jobs[:256])
        t = time.time()
        res = ar.run_branches(cache, jobs)
        dt = time.time() - t
        print(f"new: {len(jobs)} jobs in {dt:.1f}s, errors={sum(bool(r[0]) for r in res)}")
        with (a.out / "new.pkl").open("wb") as fh:
            pickle.dump((hands, pos, jobs, res), fh)
        ar.close()
    elif a.stage == "old":
        os.environ.update(MJ_GRAPH_FIXED_BATCH="64", MJ_GRAPH_MAX_BATCH="256")
        import torch
        from mjselfplay import load_libriichi
        from mjselfplay.engines import PolicyEngine, load_policy

        with (a.out / "new.pkl").open("rb") as fh:
            hands, pos, jobs, _ = pickle.load(fh)
        d = torch.device("cuda:0")
        eng = [PolicyEngine(load_policy(p, d), d, name=str(i), temperature=0.0)
               for i, p in enumerate([init_paths[2], *init_paths[1:]])]
        for e in eng:
            e.branch_actions_only = True
        t = time.time()
        res = load_libriichi().arena.KyokuSim().run(eng, [(hands[n][1], pos[n][2], x, s, seat) for n, x, s, seat in jobs])
        print(f"old: {len(jobs)} jobs in {time.time() - t:.1f}s, errors={sum(bool(r[0]) for r in res)}")
        with (a.out / "old.pkl").open("wb") as fh:
            pickle.dump(res, fh)
    else:
        with (a.out / "new.pkl").open("rb") as fh:
            _, _, _, new = pickle.load(fh)
        with (a.out / "old.pkl").open("rb") as fh:
            old = pickle.load(fh)
        same = np.array([tuple(x[1]) == tuple(y[1]) and x[2:6] == y[2:6] for x, y in zip(new, old)])
        print(f"round_end_exact_match: {same.sum()}/{len(same)} = {same.mean():.4%}")


if __name__ == "__main__":
    main()
