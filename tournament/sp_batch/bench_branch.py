"""Replay identical paired branches on two private extensions in separate processes."""

import argparse
import gzip
import hashlib
import json
import os
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .accelerate import ROOT
    from .arena import FrozenArena
else:
    from accelerate import ROOT
    from arena import FrozenArena


def default_models(v9_dir=None):
    dirs = []
    if v9_dir is not None:
        dirs.append(Path(v9_dir))
    env_v9 = os.getenv("MAQUE_V9_RUNS")
    if env_v9:
        dirs.append(Path(env_v9))
    dirs.append(ROOT / "runs/v9")
    paths = []
    for line in ("L0", "L-3", "L+3"):
        candidates = [d / line / "snapshots/it00200.pt" for d in dirs]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            raise FileNotFoundError(
                f"Could not locate {line} snapshot; pass --model three times or set --v9-dir / MAQUE_V9_RUNS."
            )
        paths.append(found)
    return ["policy:" + str(p) for p in paths]


def make_inputs(arena, folder):
    """One engineering wall, rotated four ways. Keep legal discards and reactions."""
    folder.mkdir(parents=True)
    table = arena.native.arena.Table(log_dir=str(folder))
    table.play(
        arena.engines,
        [[int(s != r) for s in range(4)] for r in range(4)],
        [(849231901, 0x53504252)] * 4,
        [str(r) for r in range(4)],
    )
    groups = [[], []]
    for seat in range(4):
        state = arena.native.state.PlayerState(seat)
        prefix = []
        with gzip.open(next(folder.glob(f"{seat}*")), "rt") as f:
            for line in f:
                if '"start_kyoku"' in line:
                    prefix = []
                if state.update(line).can_act:
                    _, mask = state.encode_obs(4, False)
                    acts = np.flatnonzero(mask).tolist()
                    if len(acts) > 1:
                        groups[int(acts[0] >= 37)].append((prefix + [line], seat, acts))
                prefix.append(line)
    rng = np.random.default_rng(20261223)
    for group in groups:
        rng.shuffle(group)
    roots = [
        g.pop()
        for _ in range(min(len(groups[0]) // 2, len(groups[1]), 32))
        for g in (groups[0], groups[0], groups[1])
    ]
    if not roots:
        raise RuntimeError("no paired roots")
    return roots


def jobs_for(roots, k, cached=False):
    for i, (lines, seat, actions) in enumerate(roots):
        for action in actions + [-1]:
            for opp in (1, 0, 2):
                who = [0 if p == seat else opp for p in range(4)]
                for v in range(k):
                    key = (i,) if cached else (lines, seat)
                    yield *key, action, 849_231_901 + i * 100003 + v, who


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lib")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--jobs", type=int, default=4096)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--cached", action="store_true", help="use indexed jobs and GPU root_policy")
    p.add_argument("--service", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sizes", nargs="+", type=int)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--compare", type=Path)
    p.add_argument("--v9-dir", type=Path, help="v9 runs directory for default 3-model panel")
    p.add_argument("--model", action="append", help="repeat three times to override the default panel")
    a = p.parse_args()
    if min(a.jobs, a.batch, a.k, a.repeat) < 1 or (a.model and len(a.model) != 3):
        p.error("positive counts and three model specs required")
    if a.workers < 1 or (a.workers > 1 and not (a.service and a.cached)):
        p.error("parallel producers require --service --cached")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(a.gpu)
    specs = a.model or default_models(a.v9_dir)
    with FrozenArena(specs, a.gpu, verify=a.verify, profile=a.profile, extension=a.lib) as ar:
        if a.service:
            ar.start_service(a.sizes, workers=a.workers)
        if not a.inputs.exists():
            roots = make_inputs(ar, a.out / "games")
            with gzip.open(a.inputs, "xt") as f:
                json.dump(roots, f)
        with gzip.open(a.inputs, "rt") as f:
            roots = json.load(f)
        jobs = list(islice(jobs_for(roots, a.k, a.cached), a.jobs))
        if len(jobs) != a.jobs:
            raise ValueError("not enough jobs, increase --k")
        cfg = dict(
            args=vars(a),
            models=specs,
            gpu=torch.cuda.get_device_name(a.gpu),
            torch=torch.__version__,
            lib=ar.native.__file__,
            inputs_sha256=hashlib.sha256(a.inputs.read_bytes()).hexdigest(),
            env={k: v for k, v in os.environ.items() if k.startswith(("MJ_", "SPB_", "RAYON_"))},
        )
        (a.out / "config.json").write_text(json.dumps(cfg, default=str, indent=2), encoding="utf-8")
        sim = ar.native.arena.KyokuSim()
        # Warm every model on the same workload, including simultaneous reactions.
        sim.run(ar.engines, list(jobs_for(roots[:4], 1)))
        if a.cached:
            hands = [lines for lines, _, _ in roots]
            cache = ar.prepare_branches(
                hands, [(i, len(lines) - 1, s) for i, (lines, s, _) in enumerate(roots)]
            )
            actions, logp, masks = ar.root_policy(cache)
            reference = []
            for lines, seat, _ in roots:
                state = ar.native.state.PlayerState(seat)
                for line in lines:
                    state.update(line)
                reference.append(state.encode_obs(4, False))
            old = ar.engines[0].react_batch(*map(np.stack, zip(*reference)), None)
            for actual, target in zip((actions, logp, masks), old):
                np.testing.assert_array_equal(actual, target)
            print("root policies matched", len(roots))
        expected = json.loads(a.compare.read_text(encoding="utf-8")) if a.compare else None
        for it in range(a.repeat):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ar.batch.stats.clear()
            if a.service:
                ar.service.stats.clear()
            ar.batch.count[:] = [0] * 4
            t = time.perf_counter()
            if a.cached:
                results = ar.run_branches(cache, jobs, a.batch)
            else:
                results = []
                for j in range(0, len(jobs), a.batch):
                    results.extend(sim.run(ar.engines, jobs[j : j + a.batch]))
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t
            raw = json.dumps(results)
            (a.out / f"{it}.json").write_text(raw, encoding="utf-8")
            if len(results) != len(jobs) or any(x[0] for x in results):
                raise RuntimeError((len(results), [x[0] for x in results if x[0]][:3]))
            if expected is None:
                expected = json.loads(raw)
            matched = sum(x == y for x, y in zip(json.loads(raw), expected))
            record = dict(
                it=it,
                seconds=seconds,
                jobs=len(results),
                matched=matched,
                decisions=sum(x[-1] for x in results),
                jobs_s=len(results) / seconds,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
                verify=ar.batch.count,
                stats=ar.batch.stats,
                service=dict(ar.service.stats) if a.service else None,
            )
            print(json.dumps(record), flush=True)
            with (a.out / "timing.jsonl").open("a", encoding="utf-8") as f:
                print(json.dumps(record), file=f)
            if matched != len(results) or len(expected) != len(results):
                raise AssertionError("branch outputs differ")


if __name__ == "__main__":
    main()
