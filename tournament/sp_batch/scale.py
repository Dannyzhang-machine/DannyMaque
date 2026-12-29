"""Throughput stress test. Synthetic multi-model mix, not a tournament schedule."""

import argparse
import json
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

if os.name != "nt":
    import resource

import torch

if __package__:
    from .accelerate import RL, ROOT
    from .arena import FrozenArena
else:
    from accelerate import RL, ROOT
    from arena import FrozenArena


def roster(root, v9_dir=None):
    v9 = Path(v9_dir) if v9_dir is not None else Path(os.getenv("MAQUE_V9_RUNS", root / "runs" / "v9"))
    policy = root / "models/policy/rl_it240_20261124.pt"
    if not policy.exists():
        policy = root / "models/policy/it240.pt"
    m_deep = root / "models/baselines/m_deep/model_bestpoint_danny.pth"
    models = [
        f"policy:{policy}",
        f"mortal:{root}/models/baselines/mortal_community/mortal_582500.pth",
        f"mortal:{m_deep}",
    ]
    if v9.is_dir():
        for iteration in (20, 40, 60, 80, 110, 140, 170, 200):
            files = sorted(v9.glob(f"L*/snapshots/it{iteration:05d}.pt"))
            if files:
                models.extend("policy:" + str(x) for x in files)
    if len(models) < 4:
        raise ValueError(f"Expected at least 4 models (pass --models or set --v9-dir; checked {v9})")
    return models


def schedule(count, walls, start):
    rng = random.Random(20261222)
    seats, seeds = [], []
    for offset in range(0, walls, count):
        order = list(range(count))
        rng.shuffle(order)
        delta = rng.sample(range(count), 4)
        for j in range(min(count, walls - offset)):
            table = [order[(j + d) % count] for d in delta]
            for r in range(4):
                seats.append(table[r:] + table[:r])
                seeds.append((start + offset + j, 0x53504232))
    return seats, seeds


@contextmanager
def open_table(models, gpu, original):
    if not original:
        with FrozenArena(models, gpu) as arena:
            yield arena.play_with_stats
        return
    sys.path.insert(0, str(RL))
    import mjselfplay
    from mjselfplay.evaluate import make_engine

    torch.cuda.set_device(gpu)
    device = torch.device("cuda", gpu)
    table = mjselfplay.load_libriichi().arena.Table()
    players = [make_engine(spec, device, "player" + str(i)) for i, spec in enumerate(models)]
    for player in players:
        player.branch_actions_only = True
    yield lambda seats, seeds: table.play_with_stats(players, seats, seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--original", action="store_true", help="use original native extension and agents")
    ap.add_argument("--models", nargs="+", help="explicit model specs ('policy:PATH' or 'mortal:PATH')")
    ap.add_argument("--v9-dir", type=Path, help="optional v9 runs directory for snapshot roster")
    ap.add_argument("--start", type=int, default=848000000)
    ap.add_argument("--walls", nargs="+", type=int, default=[140, 560])
    ap.add_argument("--save", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    models = args.models or roster(ROOT, v9_dir=args.v9_dir)
    print(
        json.dumps(
            dict(
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                models=models,
                gpu=torch.cuda.get_device_name(args.gpu),
                threads=os.getenv("RAYON_NUM_THREADS"),
            )
        ),
        flush=True,
    )
    begin = time.perf_counter()
    with open_table(models, args.gpu, args.original) as play:
        print("load_s", time.perf_counter() - begin, flush=True)
        previous = None
        for w in args.walls:
            seats, seeds = schedule(len(models), w, args.start)
            t = time.perf_counter()
            cpu = time.process_time()
            res = play(seats, seeds)
            sec = time.perf_counter() - t
            cpu = time.process_time() - cpu
            if previous is not None:
                n = min(len(previous), len(res))
                if previous[:n] != res[:n]:
                    raise ValueError(f"results changed with block size among first {n} games")
            if len(res) != 4 * w:
                raise ValueError("incomplete games")
            previous = res
            with open(f"{args.save}.{w}.json", "w", encoding="utf-8") as f:
                json.dump(dict(seats=seats, seeds=seeds, responses=res), f, default=list)
            print(
                json.dumps(
                    dict(
                        walls=w,
                        games=len(res),
                        seconds=sec,
                        cpu_seconds=cpu,
                        gps=len(res) / sec,
                        maxrss_kib=(
                            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                            if os.name != "nt"
                            else None
                        ),
                        peak_reserved_mib=torch.cuda.max_memory_reserved(args.gpu) / 2**20,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
