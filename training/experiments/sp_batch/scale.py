"""Throughput stress test. Synthetic 35-model mix, not a tournament schedule."""

from pathlib import Path
import argparse
import json
import os
import random
import time

if os.name != "nt":
    import resource
import sys
from contextlib import contextmanager
import torch

if __package__:
    from .arena import FrozenArena
else:
    from arena import FrozenArena


def roster(root):
    v9 = root / "training/v9_scoring_20261217/runs/v9"
    policy = root / "models/policy/rl_it240_20261124.pt"
    if not policy.exists():
        policy = root / "models/policy/it240.pt"
    models = [
        f"policy:{policy}",
        f"mortal:{root}/models/baselines/mortal_community/mortal_582500.pth",
        f"mortal:{root}/models/baselines/danny_bestpoint/model_bestpoint_danny.pth",
    ]
    for iteration in (20, 40, 60, 80, 110, 140, 170, 200):
        files = sorted(v9.glob(f"L*/snapshots/it{iteration:05d}.pt"))
        if len(files) != 4:
            raise ValueError("expected four v9 training lines on this machine")
        models.extend("policy:" + str(x) for x in files)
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
    root = Path(os.getenv("MAQUE_ROOT", Path.home() / "DannyMaque"))
    sys.path.insert(0, str(root / "training" / os.getenv("MAQUE_RL", "selfplay_v2_20261119")))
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
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--original", action="store_true", help="use original native extension and agents")
    ap.add_argument("--start", type=int, default=848000000)
    ap.add_argument("--walls", nargs="+", type=int, default=[140, 560])
    ap.add_argument("--save", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    models = roster(Path(os.getenv("MAQUE_ROOT", Path.home() / "DannyMaque")))
    print(
        json.dumps(
            dict(
                args=vars(args),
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
            with open(f"{args.save}.{w}.json", "w") as f:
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
