"""Play frozen D1 policies with the private E3 extension (Linux)."""
import argparse
import fcntl
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import time


def load_rules():
    library = Path(__file__).resolve().parent / "lib/libriichi.so"
    if not library.is_file():
        raise FileNotFoundError(f"Build {library} with build_rules_lib.sh first")
    spec = importlib.util.spec_from_file_location("libriichi", library)
    lib = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = lib
    spec.loader.exec_module(lib)
    print("libriichi:", lib.__file__, flush=True)
    assert Path(lib.__file__).resolve() == library
    return lib


libriichi = load_rules()
import numpy as np
import torch

from e3_layout import BLOCK, FIRST, PRIORITY, RESULTS, V3, VARIANTS, blocks, part
from settings import KEY, SEED, SPECS

# D1 uses the frozen selfplay package on the server. A source checkout may
# have only training/selfplay. Both loaders honor the preloaded sys.modules.
training = V3.parents[1] / "training"
sys.path.append(str(training / "selfplay"))
from common import load_libriichi, utilities
from dual_tournament import STAT_KEYS
from mjselfplay.evaluate import make_engine

assert load_libriichi() is libriichi
OPTIONS = {"standard": {}, "shared": {"ron_rule": "shared"},
           "double": {"ron_rule": "double"}, "east": {"game_length": 4}}


@lru_cache(maxsize=3)
def engine(name, device):
    return make_engine(SPECS[name], torch.device(device), name)


def game_arrays(raw, count, rotations):
    if len(raw) != count * len(rotations):
        raise ValueError("Incomplete common-wall block")

    def group(values, dtype):
        arr = np.asarray(values, dtype=dtype)
        arr = arr.reshape((count, len(rotations)) + arr.shape[1:])
        return np.repeat(arr, 4, axis=1) if len(rotations) == 1 else arr

    scores = group([r[0] for r in raw], "i4")
    ranks = group([list(r[1]) for r in raw], "i1")
    if ranks.shape != (count, 4, 4) or not np.all(np.sort(ranks, axis=2) == np.arange(4)):
        raise ValueError("Invalid per-seat ranks")
    if scores.shape != ranks.shape or not np.all(scores.sum(2) == 100000):
        raise ValueError("Invalid terminal scores")
    style = group([r[4] for r in raw], "i4")
    if style.shape != (*ranks.shape, len(STAT_KEYS)):
        raise ValueError("Invalid per-seat style counters")
    return dict(scores=scores, ranks=ranks, saint3=utilities(scores, ranks)[1],
                hands=group([r[2] for r in raw], "i2"), draws=group([r[3] for r in raw], "i2"),
                style=style, style_keys=np.asarray(STAT_KEYS))


def play(job, device, dest):
    variant, base, opp, start = job
    champion, focal = engine(opp, device), engine(base, device)
    models = [champion] if focal is champion else [champion, focal]
    focal_idx = len(models) - 1
    rotations = [0] if focal is champion else list(range(4))
    seeds = np.arange(SEED + start, SEED + start + BLOCK, dtype=np.int64)
    seats = [[focal_idx if s == r else 0 for s in range(4)] for _ in seeds for r in rotations]
    pairs = [(int(seed), KEY) for seed in seeds for _ in rotations]
    begin = time.monotonic()
    table = libriichi.arena.Table(disable_progress_bar=True, **OPTIONS[variant])
    raw = table.play_with_stats(models, seats, pairs)
    arrays = game_arrays(raw, BLOCK, rotations)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays, seeds=seeds, unique_games=np.asarray(len(raw)),
                                elapsed=np.asarray(time.monotonic() - begin))
            stream.close()
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(job, len(raw), "games", f"{time.monotonic() - begin:.1f}s", flush=True)


def claim(job, device, blocking=False):
    variant, base, opp, start = job
    dest = part(RESULTS / variant / "parts", base, opp, start)
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            return
        if not dest.is_file():
            play(job, device, dest)


def run(args):
    if not 0 <= args.worker_id < args.workers:
        raise ValueError("Expected 0 <= worker-id < workers")
    torch.set_num_threads(1)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(device)
    if "standard" in args.variant:
        claim(FIRST, device, blocking=True)
    for variant in PRIORITY:
        if variant in args.variant:
            todo = [(variant, *cell) for cell in blocks() if (variant, *cell) != FIRST]
            for job in [*todo[args.worker_id::args.workers], *todo]:
                claim(job, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--gpu", type=int, default=0, help="Visible CUDA device index")
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    run(parser.parse_args())
