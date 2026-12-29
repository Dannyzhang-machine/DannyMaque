"""H-batch overnight GPU arena worker (reuses exact D1/F1/F2 wall seeds, block format,
file locking, and atomic writes, plus a hard --deadline-epoch guard so every job
terminates cleanly before Beijing 2026-12-07 08:45).

Supported modes:
  - h3a_g1a:  21 new directed cells adding q_g1a (G1a it150) to Strong-10 (200 walls x 4 rot)
  - h3b_g1b:  21 new directed cells adding q_g1b (G1b it150) to Strong-10 (200 walls x 4 rot)
  - h4_f2_it240_first: F2 48 mixed lineups walls 300..599 (24 it240 lineups FIRST, then other 24)
  - h4_f2_non_it240:   F2 24 non-it240 mixed lineups walls 300..599 (zero overlap with node-a)
"""
from __future__ import annotations

import argparse
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXPL = HERE.parent
ROOT = EXPL.parent
for p in (str(EXPL / "v4_final"), str(EXPL / "v2"), str(EXPL), str(ROOT / "training/selfplay")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import load_libriichi, utilities  # noqa: E402
from dual_tournament import STAT_KEYS  # noqa: E402
from mjselfplay.evaluate import make_engine  # noqa: E402

libriichi = load_libriichi()

SEED = 2026112900
KEY = 0x56323131
BLOCK = 25
WALLS_MAT = 200
STRONG10 = ["it240", "saint3", "rl_v1", "pi0", "S42", "Clone_Furo", "Clone_Menzen",
            "m298k", "m582500", "MortalC"]


def resolve_specs(challenger_name: str | None = None, challenger_ckpt: str | None = None) -> dict[str, str]:
    """Resolve all 10 Strong-10 checkpoints on either node-a or node-b."""
    def pick(*rels):
        for r in rels:
            p = ROOT / r
            if p.is_file():
                return str(p)
        raise FileNotFoundError(f"Missing checkpoint; tried {rels} under {ROOT}")

    specs = {
        "it240":        "policy:" + pick("models/policy/it240.pt", "models/policy/rl_it240_20261124.pt"),
        "saint3":       "policy:" + pick("models/policy/saint3_it200.pt", "models/policy/saint3_it200_20261124.pt"),
        "rl_v1":        "policy:" + pick("models/policy/rl_v1_20261019.pt"),
        "pi0":          "policy:" + pick("models/policy/pi0_bc_20261016.pt"),
        "S42":          "mortal:" + pick("models/baselines/mortal_s42/s42-inference.pth"),
        "Clone_Furo":   "policy:" + pick("explanation/runs/paper_3090/clones/Clone_Furo.pt"),
        "Clone_Menzen": "policy:" + pick("explanation/runs/paper_3090/clones/Clone_Menzen.pt"),
        "m298k":        "mortal:" + pick("models/baselines/mortal_298k/mortal_298k.pth"),
        "m582500":      "mortal:" + pick("models/baselines/mortal_community/mortal_582500.pth"),
        "MortalC":      "mortal:" + pick("software/Model/checkpoint/model_bestpoint_danny.pth",
                                         "models/baselines/danny_bestpoint/model_bestpoint_danny.pth"),
    }
    if challenger_name and challenger_ckpt:
        specs[challenger_name] = "policy:" + str(Path(challenger_ckpt).resolve())
    return specs


def load_lineups(lineups_file: Path):
    return json.loads(lineups_file.read_text(encoding="utf-8"))["lineups"]


def build_jobs(mode: str, challenger_name: str | None, lineups_file: Path | None):
    if mode in ("h3a_g1a", "h3b_g1b"):
        assert challenger_name
        # 10 focal cells (q vs 3x opp) + 10 opp-focal cells (opp vs 3x q) + 1 self diagonal
        cells = [(challenger_name, x) for x in STRONG10] + [(x, challenger_name) for x in STRONG10]
        cells.append((challenger_name, challenger_name))
        return [("MAT", a, b, s) for a, b in cells for s in range(0, WALLS_MAT, BLOCK)]
    if mode in ("h4_f2_it240_first", "h4_f2_non_it240"):
        assert lineups_file is not None
        ls = load_lineups(lineups_file)
        if mode == "h4_f2_it240_first":
            order = sorted(range(len(ls)), key=lambda i: ("it240" not in ls[i], i))
        else:
            order = [i for i in range(len(ls)) if "it240" not in ls[i]]
        # Walls 300..599 (adds 300 new walls on top of F2's existing 0..299!)
        # Wave 1: 300..499 (+200 walls -> 500 total), Wave 2: 500..599 (+100 walls -> 600 total)
        w1 = [("F2", f"L{i:02d}", None, s) for i in order for s in range(300, 500, BLOCK)]
        w2 = [("F2", f"L{i:02d}", None, s) for i in order for s in range(500, 600, BLOCK)]
        return w1 + w2
    raise ValueError(f"Unknown mode {mode}")


def game_arrays(raw, count, rotations):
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
    return dict(scores=scores, ranks=ranks, saint3=utilities(scores, ranks)[1],
                hands=group([r[2] for r in raw], "i2"), draws=group([r[3] for r in raw], "i2"),
                style=style, style_keys=np.asarray(STAT_KEYS))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["h3a_g1a", "h3b_g1b", "h4_f2_it240_first", "h4_f2_non_it240"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--challenger-name", default=None)
    p.add_argument("--challenger-ckpt", default=None)
    p.add_argument("--lineups", type=Path, default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--deadline-epoch", type=float, default=0.0)
    args = p.parse_args()

    torch.set_num_threads(1)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(device)
    specs = resolve_specs(args.challenger_name, args.challenger_ckpt)
    ls = load_lineups(args.lineups) if args.lineups else None

    @lru_cache(maxsize=16)
    def engine(name):
        return make_engine(specs[name], torch.device(device), name)

    def part_path(job):
        stage, a, b, start = job
        cell = f"{a}__{b}" if stage == "MAT" else a
        return args.out / "parts" / cell / f"{start:04d}.npz"

    def play(job, dest):
        stage, a, b, start = job
        seeds = np.arange(SEED + start, SEED + start + BLOCK, dtype=np.int64)
        extra = {}
        if stage == "MAT":
            champion, focal = engine(b), engine(a)
            models = [champion] if focal is champion else [champion, focal]
            fi = len(models) - 1
            rotations = [0] if focal is champion else list(range(4))
            seats = [[fi if s == r else 0 for s in range(4)] for _ in seeds for r in rotations]
        else:
            names = ls[int(a[1:])]
            models = [engine(n) for n in names]
            rotations = list(range(4))
            order = np.array([[(s - r) % 4 for s in range(4)] for r in rotations], dtype=np.int8)
            seats = [order[r].tolist() for _ in seeds for r in rotations]
            extra = dict(lineup=np.asarray(names), order=order)
        pairs = [(int(s), KEY) for s in seeds for r in rotations]
        begin = time.monotonic()
        raw = libriichi.arena.Table(disable_progress_bar=True).play_with_stats(models, seats, pairs)
        arrays = game_arrays(raw, BLOCK, rotations)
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
        print(time.strftime("%H:%M:%S"), args.mode, job, len(raw), "games",
              f"{time.monotonic() - begin:.1f}s", flush=True)

    todo = build_jobs(args.mode, args.challenger_name, args.lineups)
    ordered = [*todo[args.worker_id::args.workers], *todo]
    for job in ordered:
        if args.deadline_epoch > 0 and time.time() >= args.deadline_epoch:
            print(time.strftime("%H:%M:%S"), f"worker {args.worker_id} reached deadline; stopping cleanly", flush=True)
            break
        dest = part_path(job)
        if dest.is_file():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not dest.is_file():
                play(job, dest)
    print(time.strftime("%H:%M:%S"), args.mode, f"worker {args.worker_id} done", flush=True)


if __name__ == "__main__":
    main()
