"""F1 / F2 common-wall workers: D1 engine and block format, E3 locking and atomic writes."""
import argparse
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
import time

from layout import BLOCK, KEY, RESULTS, SEED, SPECS, f1_jobs, f2_jobs, lineups, part, plan
import numpy as np
import torch
from common import load_libriichi, utilities
from dual_tournament import STAT_KEYS
from mjselfplay.evaluate import make_engine

libriichi = load_libriichi()


@lru_cache(maxsize=16)
def engine(name, device):
    return make_engine(SPECS[name], torch.device(device), name)


def game_arrays(raw, count, rotations):
    """Same checks and arrays as explanation/v2/arena.py:game_arrays."""
    if len(raw) != count * len(rotations):
        raise ValueError("Incomplete common-wall block")

    def group(values, dtype):
        a = np.asarray(values, dtype=dtype)
        a = a.reshape((count, len(rotations)) + a.shape[1:])
        return np.repeat(a, 4, axis=1) if len(rotations) == 1 else a

    scores = group([r[0] for r in raw], "i4")
    ranks = group([list(r[1]) for r in raw], "i1")
    if ranks.shape != (count, 4, 4) or not (np.sort(ranks, axis=2) == np.arange(4)).all():
        raise ValueError("Invalid per-seat ranks")
    if scores.shape != ranks.shape or not np.all(scores.sum(2) == 100000):
        raise ValueError("Invalid terminal scores")
    style = group([r[4] for r in raw], "i4")
    if style.shape != (*ranks.shape, len(STAT_KEYS)):
        raise ValueError("Invalid per-seat style statistics")
    return dict(scores=scores, ranks=ranks, saint3=utilities(scores, ranks)[1],
                hands=group([r[2] for r in raw], "i2"), draws=group([r[3] for r in raw], "i2"),
                style=style, style_keys=np.asarray(STAT_KEYS))


def play(job, device, dest, count=BLOCK):
    stage, a, b, start = job
    seeds = np.arange(SEED + start, SEED + start + count, dtype=np.int64)
    extra = {}
    if stage == "F1":
        champion, focal = engine(b, device), engine(a, device)
        models = [champion] if focal is champion else [champion, focal]
        fi = len(models) - 1
        rotations = [0] if focal is champion else list(range(4))
        seats = [[fi if s == r else 0 for s in range(4)] for _ in seeds for r in rotations]
    else:
        names = lineups()[int(a[1:])]
        models = [engine(n, device) for n in names]
        rotations = list(range(4))
        # rotation r, seat s plays lineup[(s - r) % 4]; order[r, s] records it.
        order = np.array([[(s - r) % 4 for s in range(4)] for r in rotations], dtype=np.int8)
        seats = [order[r].tolist() for _ in seeds for r in rotations]
        extra = dict(lineup=np.asarray(names), order=order)
    pairs = [(int(s), KEY) for s in seeds for _ in rotations]
    begin = time.monotonic()
    raw = libriichi.arena.Table(disable_progress_bar=True).play_with_stats(models, seats, pairs)
    arrays = game_arrays(raw, count, rotations)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays, **extra, seeds=seeds, unique_games=np.asarray(len(raw)),
                                elapsed=np.asarray(time.monotonic() - begin))
            stream.close()
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(time.strftime("%H:%M:%S"), job, len(raw), "games", f"{time.monotonic() - begin:.1f}s", flush=True)
    return arrays


def claim(job, device):
    dest = part(job)
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not dest.is_file():
            play(job, device, dest)


def smoke(device):
    """One game per new checkpoint: seat 0, against three it240, first D1 wall."""
    out = {}
    for name in ("m298k", "m582500", "MortalC"):
        e = engine(name, device)
        raw = libriichi.arena.Table(disable_progress_bar=True).play_with_stats(
            [engine("it240", device), e], [[1, 0, 0, 0]], [(SEED, KEY)])
        scores, ranks = list(raw[0][0]), list(raw[0][1])
        assert sum(scores) == 100000 and sorted(ranks) == [0, 1, 2, 3]
        out[name] = dict(spec=SPECS[name], geometry=list(getattr(e, "geometry", [])),
                         scores=[int(x) for x in scores], ranks=[int(x) for x in ranks])
        print(name, out[name], flush=True)
    (RESULTS / "smoke.json").write_text(json.dumps(out, indent=1) + "\n")


def run(args):
    torch.set_num_threads(1)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(device)
    lineups()  # fixed once, before any F2 block
    for jobs in (f1_jobs, f2_jobs):  # F1 first: F2 is claimed only when no F1 block is free
        todo = jobs()
        for job in [*todo[args.worker_id::args.workers], *todo]:
            claim(job, device)
    print("no unclaimed blocks left; plan", plan(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        smoke(f"cuda:{args.gpu}")
    else:
        run(args)
