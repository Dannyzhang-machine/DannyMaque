"""Run paired v16 continuations. One model pool per card, raw results per block.

python space.py run LO HI GPU OUT [--walls 6 --pre 16 --keep 8 --k 8 --batch 4096]
Use GPU=0,1 for two local GPUs. Each decision and all its paired draws stay on
one card. Only play to the end of the current hand. GRP estimates final ranks.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1] if (HERE.parents[1] / "training/libriichi").is_dir() else Path.home() / "DannyMaque"
ROOT = Path(os.getenv("MAQUE_ROOT", DEFAULT_ROOT))
SPB = HERE if (HERE / "arena.py").exists() else ROOT / "training/sp_threshold_20261223"
if not SPB.is_dir():
    SPB = ROOT / "training/experiments/sp_batch"
sys.path.insert(0, str(SPB))
if not (SPB / "branch_selection.py").is_file():
    sys.path.insert(1, str(ROOT / "training/selfplay/mjselfplay"))
import branch_selection as selection

V9 = ("training/v9_scoring_20261217/runs/v9", "explanation/runs/d_elo_20261222/models_4080/runs/v9",
      "explanation/v16_mahjong_space/models", "server_archives/20261222_v9/3090/runs/v9",
      "server_archives/20261222_v9/4080/runs/v9")
LINES = ("L0", "L-3", "L+3")
TABLES = {"A": 1, "Z": 0, "C": 2}
ORIGIN, KEY = 760_000_000, 0x53504143


def log(**record):
    # Both workers write to the same pipe. Emit the newline in the same write.
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()


def model(line):
    for parent in V9:
        path = ROOT / parent / line / "snapshots/it00200.pt"
        if path.is_file():
            return path
    raise FileNotFoundError(line)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table_name(block):
    return tuple(TABLES)[block % len(TABLES)]


def games(a, block):
    for v in range(a.walls):
        for r in range(4):
            yield a.origin + block * a.walls + v, r


def play(ar, a, blocks):
    """Batch several blocks into one Table call, preserving each wall and seat."""
    start = time.monotonic()
    lineups, seeds, names = [], [], []
    for b in blocks:
        opp = TABLES[table_name(b)]
        folder = f"logs_{b:05d}"
        (a.out / folder).mkdir(exist_ok=True)
        for w, r in games(a, b):
            lineups.append([0 if s == r else opp for s in range(4)])
            seeds.append((w, KEY))
            names.append(f"{folder}/{w}_{r}")
    table = ar.native.arena.Table(log_dir=str(a.out))
    if len(table.play(ar.engines, lineups, seeds, names)) != len(seeds):
        raise RuntimeError("incomplete table output")
    end = time.monotonic()
    log(event="tables", gpu=ar.device.index, blocks=blocks, games=len(seeds), start=start, finish=end)
    return (end - start) / len(blocks)


def prepare(ar, a, b):
    from mjgrp.extract import extract_text

    rng = np.random.default_rng([KEY, b])
    hands, positions, meta, bounds = [], [], [], []
    for w, r in games(a, b):
        with gzip.open(a.out / f"logs_{b:05d}/{w}_{r}", "rt", encoding="utf-8") as f:
            lines = [line.rstrip("\n") for line in f if line.strip()]
        state = ar.native.state.PlayerState(r)
        at = [i for i, line in enumerate(lines) if state.update(line).can_act]
        pick = sorted(rng.choice(at, min(a.pre, len(at)), False).tolist())
        boundary = extract_text("\n".join(lines)).boundaries.astype(np.int64)
        starts = [i for i, x in enumerate(lines) if '"start_kyoku"' in x]
        for i in pick:
            positions.append((len(hands), i, r))
            bounds.append((boundary, int(np.searchsorted(starts, i, "right")) - 1))
            meta.append((w, r, i, len(at), len(pick)))
        hands.append(lines)
    cache = ar.prepare_branches(hands, positions)
    act, q, masks = ar.root_policy(cache)
    q = q.astype("d")
    q[~masks] = -np.inf
    p = np.exp(q - q.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    many = masks.sum(1) > 1
    if a.all_actions:
        inc = np.where(many, np.clip(np.maximum(1 - p.max(1), .05) * 1.5, 0, 1) * a.keep / 8, 0)
        keep = np.flatnonzero(rng.random(len(p)) < inc)
        inclusion = inc[keep]
        cand = masks[keep]
        audit = np.zeros(len(keep), dtype=bool)
        explore = np.zeros_like(cand)
    else:
        keep, inclusion, cand, audit, explore = selection.select_rollouts(p, masks, rng, a.keep)
    selected = np.array(meta)[keep]
    weight = selected[:, 3] / selected[:, 4] / inclusion / (4 * a.walls)
    raw = dict(table=table_name(b), meta=selected, mask=masks[keep], action=act[keep],
               cand=cand, audit=audit, explore=explore,
               prob=p[keep].astype("f"), weight=weight, games=4*a.walls, drawn=len(p), many=many.mean())
    return cache, keep, [bounds[i] for i in keep], raw


def prepare_jobs(ar, a, b):
    start = time.monotonic()
    cache, keep, bounds, raw = prepare(ar, a, b)
    jobs, ref = [], []
    for j, i in enumerate(keep):
        wall, seat, event = map(int, raw["meta"][j, :3])
        for c, x in enumerate(np.flatnonzero(raw["mask"][j])):
            # Preserve the legal-action index for the raw arrays. Unplayed
            # slots retain NaN ranks and never consume a simulation job.
            if not raw["cand"][j, x]:
                continue
            for t, e in enumerate(TABLES.values()):
                seats = [0 if s == seat else e for s in range(4)]
                for v in range(a.k):
                    seed = (wall * 1_000_003 + seat * 7_919 + event * 104_729 + v * 15_485_863) % (1 << 62)
                    jobs.append((int(i), int(x), seed, seats))
                    ref.append((j, c, t, v))
    return start, time.monotonic(), cache, bounds, raw, jobs, ref


def simulate(ar, a, b, play_s, prepared):
    start, ready, cache, bounds, raw, jobs, ref = prepared.result()
    begin = time.monotonic()
    results = ar.run_branches(cache, jobs, a.batch)
    if len(results) != len(jobs):
        raise RuntimeError("incomplete continuation batch")
    if a.check:
        own = [z for z, (_, x, _, _) in enumerate(jobs) if x == raw["action"][ref[z][0]]]
        alt = ar.run_branches(cache, [(jobs[z][0], -1, *jobs[z][2:]) for z in own], a.batch)
        if len(alt) != len(own) or any(y[0] or results[z][:6] != y[:6] for z, y in zip(own, alt)):
            raise AssertionError("forced and greedy root actions differ")
    return b, raw, bounds, ref, results, (play_s, start, ready, begin, time.monotonic())


def estimate(grp, seqs, device):
    """Same causal GRP padding as grp_log_probs, one upload and download per batch."""
    import torch

    with torch.inference_mode():
        for start in range(0, len(seqs), 2048):
            part = seqs[start:start+2048]
            lengths = np.asarray(list(map(len, part)), dtype=np.int64)
            arr = np.empty((len(part), lengths.max(), 7), dtype=np.int64)
            for i, seq in enumerate(part):
                arr[i, :len(seq)] = seq
                arr[i, len(seq):] = seq[-1]
            x = torch.from_numpy(arr).to(device)
            lp = grp.calibrated_log_probs(grp(x, torch.zeros(len(part), dtype=torch.long, device=device)))
            end = torch.from_numpy(lengths - 1).to(device)
            yield from lp[torch.arange(len(part), device=device), end].cpu().numpy()


def save_block(future, val, a, stream):
    import torch
    from mjeval.rollout import next_boundary
    from mjgrp.extract import ranks_from_scores

    b, raw, bounds, ref, results, times = future.result()
    play_s, start, ready, begin, end = times
    estimate_start = time.monotonic()
    n = len(bounds)
    shape = (n, int(raw["mask"].sum(1).max(initial=0)), 3, a.k)
    score = np.full(shape + (4,), -1, np.int32)
    flag = np.zeros(shape + (5,), np.int16)
    rank = np.full(shape + (4,), np.nan, np.float32)
    todo, errors = {}, []
    for (j, c, t, v), o in zip(ref, results):
        if o[0]:
            errors.append((j, c, t, v, o[0]))
            continue
        score[j, c, t, v] = o[1]
        flag[j, c, t, v] = [o[2], *map(int, o[3:6]), o[6]]
        todo.setdefault((j, *o[1], *o[2:6]), (o[:6] + (0,), []))[1].append((c, t, v))
    seqs, where = [], []
    for (j, *_), (res, cells) in todo.items():
        bnd, k = bounds[j]
        nx, fin = next_boundary(bnd[k], res)
        if fin is not None:
            y = np.array(ranks_from_scores(fin.tolist()), "f")
            for z in cells:
                rank[(j, *z)] = y
        else:
            seqs.append(np.concatenate([bnd[:k + 1], nx[None]]))
            where.append((j, cells))
    with torch.cuda.device(stream.device), torch.cuda.stream(stream):
        for lp, (j, cells) in zip(estimate(val.grp, seqs, stream.device), where, strict=True):
            y = np.exp(lp.astype("d")) @ val.perm
            for z in cells:
                rank[(j, *z)] = y
    d = [play_s, ready - start, end - begin, time.monotonic() - estimate_start]
    if errors:
        (a.out / f"{b:05d}.errors.json").write_text(json.dumps(errors, ensure_ascii=False), encoding="utf-8")
    dst = a.out / f"{b:05d}.npz"
    tmp = dst.with_suffix(".part")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, **raw, score=score, flag=flag, rank=rank, times=d, errors=len(errors))
    if errors:
        raise RuntimeError(f"{len(errors)} continuation errors in block {b}, retained {tmp}")
    tmp.replace(dst)
    log(event="block", block=b, gpu=stream.device.index, jobs=len(results), positions=n,
        audits=int(raw["audit"].sum()), extra_actions=int(raw["explore"].sum()),
        start=start, ready=ready, begin=begin, end=end, estimate_start=estimate_start,
        finish=time.monotonic(), seconds=d, estimates=len(seqs), errors=0)
    return len(results)


def worker(slot, a, groups, cursor):
    import torch
    from arena import FrozenArena

    gpu = a.gpus[slot]
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu)
    start = time.monotonic()
    specs = [f"policy:{model(line)}" for line in LINES]
    extension = SPB / "branch.pyd" if os.name == "nt" and (SPB / "branch.pyd").exists() else None
    with FrozenArena(specs, gpu, verify=a.check, extension=extension) as ar:
        from mjeval.rollout import Valuer

        val = Valuer(ROOT / "models/grp/grp_v1_20261013.pt", [1, 0, 0, -1], ar.device)
        service = ar.start_service(a.sizes, workers=a.sim_workers)
        stream = torch.cuda.Stream(device=ar.device)
        stream.wait_stream(torch.cuda.current_stream(ar.device))
        ready = time.monotonic()
        log(event="ready", gpu=gpu, model=torch.cuda.get_device_name(gpu),
            pid=os.getpid(), graph=service.sizes, torch=torch.__version__,
            streams="shared" if ar.batch.single_stream else "per_policy",
            producers=a.sim_workers, prefetch=a.prefetch, rayon=a.threads,
            precast=ar.batch.precast, load_s=ready-start)
        pending = deque()
        total = 0
        # Each card takes an initial group. Afterwards the next free card
        # claims the next group. No observations or weights pass through IPC.
        idx = slot
        with (ThreadPoolExecutor(a.prefetch, thread_name_prefix="prepare") as encoders,
              ThreadPoolExecutor(a.sim_workers, thread_name_prefix="simulate") as sims,
              ThreadPoolExecutor(1, thread_name_prefix="estimate") as writer):
            while idx < len(groups):
                # Prime the board scheduler with a bounded lookahead. Each
                # block remains independent for sampling and output. Alternate
                # the initial groups so both GPUs always get a full turn.
                blocks = [b for group in groups[idx] for b in group]
                play_s = play(ar, a, blocks)
                for b in blocks:
                    # Bound decoded prefixes and Python job arrays, not just
                    # the number of live simulation threads.
                    while len(pending) >= a.sim_workers + a.prefetch:
                        total += pending.popleft().result()
                    prepared = encoders.submit(prepare_jobs, ar, a, b)
                    job = sims.submit(simulate, ar, a, b, play_s, prepared)
                    pending.append(writer.submit(save_block, job, val, a, stream))
                # Apply backpressure before claiming another group. Leave at
                # most one active simulation per producer during Table.play.
                while len(pending) > a.sim_workers:
                    total += pending.popleft().result()
                with cursor.get_lock():
                    idx = cursor.value
                    cursor.value += 1
            while pending:
                total += pending.popleft().result()
        seconds = time.monotonic() - ready
        log(event="done", gpu=gpu, jobs=total, seconds=seconds, jobs_s=total / seconds,
            service=service.stats, verify=ar.batch.count,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run"])
    ap.add_argument("lo", type=int)
    ap.add_argument("hi", type=int)
    ap.add_argument("gpu", help="one GPU index or a comma-separated list, e.g. 0,1")
    ap.add_argument("out", type=Path)
    for n, v in dict(walls=6, pre=16, keep=8, k=selection.DRAWS, batch=4096, origin=ORIGIN, bundle=4,
                     sim_workers=4, threads=5, prefetch=2).items():
        ap.add_argument("--" + n.replace("_", "-"), type=int, default=v)
    ap.add_argument("--sizes", nargs="+", type=int, help="override the GPU-specific graph sizes")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--all-actions", action="store_true", help="legacy full enumeration for research")
    a = ap.parse_args()
    a.gpus = [int(x) for x in a.gpu.split(",")]
    if not 0 <= a.lo < a.hi or min(a.gpus) < 0 or len(set(a.gpus)) != len(a.gpus):
        ap.error("require a nonempty block range and distinct GPU indices")
    if min(a.pre, a.walls, a.keep, a.k, a.batch, a.bundle, a.sim_workers, a.threads, a.prefetch) < 1:
        ap.error("all counts must be positive")
    os.environ.update(RAYON_NUM_THREADS=str(a.threads), OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MJ_FAST_EVAL="1")
    os.environ.setdefault("SPB_POLICY_PACK", "1")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(a).items() if k not in ("lo", "hi", "gpu", "out", "mode", "gpus")}
    cfg.update(script=sha(__file__), models={l: sha(model(l)) for l in LINES},
               selection=sha(selection.__file__), p_min=selection.P_MIN if not a.all_actions else None,
               control_fraction=selection.CONTROL_FRACTION if not a.all_actions else 0,
               explore_fraction=selection.EXPLORE_FRACTION if not a.all_actions else 0,
               grp=sha(ROOT / "models/grp/grp_v1_20261013.pt"), key=KEY,
               backend={f: sha(SPB / f) for f in ("arena.py", "accelerate.py", "inference_service.py")},
               env={k: v for k, v in os.environ.items() if k.startswith(("SPB_", "MJ_GRAPH_"))})
    config = a.out / "config.json"
    if config.exists():
        if json.loads(config.read_text()) != cfg:
            raise ValueError("configuration differs, use a fresh output directory")
    else:
        with config.open("x") as fp:
            json.dump(cfg, fp, indent=2)
    todo = [b for b in range(a.lo, a.hi) if not (a.out / f"{b:05d}.npz").exists()]
    if not todo:
        return
    import torch.multiprocessing as mp

    count = min(len(a.gpus), len(todo))
    size = min(a.bundle, len(todo) // count)
    batches = [todo[i:i+size] for i in range(0, len(todo), size)]
    # Coalesce full windows round-robin. Keep short tails independently
    # claimable so a fast card can take more work.
    groups = []
    width = a.prefetch * count
    for i in range(0, len(batches), width):
        window = batches[i:i+width]
        if len(window) == width:
            groups.extend(window[j::count] for j in range(count))
        else:
            groups.extend([batch] for batch in window)
    cursor = mp.get_context("spawn").Value("q", count)
    t = time.monotonic()
    if count == 1:
        worker(0, a, groups, cursor)
    else:
        mp.spawn(worker, (a, groups, cursor), nprocs=count, join=True)
    missing = [b for b in todo if not (a.out / f"{b:05d}.npz").is_file()]
    if missing:
        raise RuntimeError(f"missing blocks: {missing}")
    log(event="complete", blocks=len(todo), seconds=time.monotonic()-t)


if __name__ == "__main__":
    main()
