"""One full simulation pipeline per process. Scheduler transfers seeds, not observations."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import time
import traceback
from pathlib import Path


def consumer(i, gpu, cores, threads, models, original, jobs, done, output):
    try:
        if cores and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, cores)
        os.environ.update(
            RAYON_NUM_THREADS=str(threads),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        t = time.monotonic()
        if __package__:
            from .scale import open_table
        else:
            from scale import open_table
        import torch

        torch.set_num_threads(1)
        torch.cuda.set_device(gpu)
        with open_table(models, gpu, original) as play:
            done.put(dict(event="ready", worker=i, gpu=gpu, cores=cores, load=time.monotonic() - t))
            while True:
                task = jobs.get()
                if task is None:
                    return
                idx, seats, seeds = task
                start = time.monotonic()
                cpu = time.process_time()
                results = play(seats, seeds)
                sec = time.monotonic() - start
                cpu = time.process_time() - cpu
                if len(results) != len(seeds):
                    raise RuntimeError("incomplete batch")
                path = output / f"{idx:05d}.json"
                tmp = path.with_suffix(".part")
                with tmp.open("x", encoding="utf-8") as f:
                    json.dump(dict(seats=seats, seeds=seeds, responses=results), f, default=list)
                tmp.replace(path)
                done.put(
                    dict(
                        event="batch",
                        worker=i,
                        gpu=gpu,
                        idx=idx,
                        games=len(results),
                        wall=sec,
                        start=start,
                        cpu=cpu,
                        finish=time.monotonic(),
                        peak_mib=torch.cuda.max_memory_reserved(gpu) / 2**20,
                    )
                )
    except BaseException:
        done.put(dict(event="error", worker=i, error=traceback.format_exc()))


def log(row):
    print(json.dumps(row, ensure_ascii=False), flush=True)


def parse_core_groups(spec: str | None) -> list[list[int]] | None:
    """Parse optional CLI affinity groups like '0,1,2,3/4,5,6,7'."""
    if not spec:
        return None
    return [[int(c) for c in g.split(",") if c.strip()] for g in spec.split("/")]


class Fleet:
    """Each queued unit should contain full seat rotations of independent walls."""

    def __init__(self, models, output, gpus=(0,), per_gpu=1, threads=4, groups=None, original=False):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.count = len(gpus) * per_gpu
        if self.count < 1 or threads < 1:
            raise ValueError("need at least one worker and one CPU thread")
        groups = groups or [None] * self.count
        if len(groups) != self.count:
            raise ValueError("one CPU set per worker required")
        config = dict(
            models=models,
            gpus=list(gpus),
            per_gpu=per_gpu,
            threads=threads,
            groups=groups,
            original=original,
            env={k: v for k, v in os.environ.items() if k.startswith(("SPB_", "MJ_GRAPH_"))},
        )
        self.timeout = float(os.getenv("SPB_WORKER_TIMEOUT", "900"))
        (self.output / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
        ctx = mp.get_context("spawn")
        self.jobs = ctx.Queue(maxsize=2 * self.count)
        self.done = ctx.Queue()
        self.procs = []
        self.idx = 0
        try:
            for i in range(self.count):
                p = ctx.Process(
                    target=consumer,
                    args=(
                        i,
                        gpus[i % len(gpus)],
                        groups[i],
                        threads,
                        models,
                        original,
                        self.jobs,
                        self.done,
                        self.output,
                    ),
                )
                p.start()
                self.procs.append(p)
            for _ in self.procs:
                self._get("ready")
        except BaseException:
            self.close(abort=True)
            raise

    def _get(self, kind):
        until = time.monotonic() + self.timeout
        while True:
            try:
                msg = self.done.get(timeout=2)
                break
            except queue.Empty:
                if time.monotonic() > until:
                    raise TimeoutError(f"No {kind} message in {self.timeout}s")
                for p in self.procs:
                    if p.exitcode is not None:
                        raise RuntimeError(f"worker {p.pid} stopped early ({p.exitcode})")
        log(msg)
        if msg["event"] != kind:
            raise RuntimeError(msg.get("error", str(msg)))
        return msg

    def run(self, batches):
        # Keep queues bounded even when the caller streams a large tournament.
        t = time.monotonic()
        active = set()
        rows = []

        def collect():
            msg = self._get("batch")
            active.remove(msg["idx"])
            rows.append(msg)

        for seats, seeds in batches:
            if not seats or len(seats) != len(seeds):
                raise ValueError("each batch needs nonempty, equally many seats and seeds")
            if len(active) >= 2 * self.count:
                collect()
            self.jobs.put((self.idx, seats, seeds))
            active.add(self.idx)
            self.idx += 1
        while active:
            collect()
        elapsed = time.monotonic() - t
        total = sum(r["games"] for r in rows)
        if not total:
            raise ValueError("no games")
        summary = dict(
            event="round",
            games=total,
            seconds=elapsed,
            gps=total / elapsed,
            cpu=sum(r["cpu"] for r in rows),
            batches=len(rows),
            workers=sorted({r["worker"] for r in rows}),
        )
        log(summary)
        return summary

    def close(self, abort=False):
        if abort:
            self.jobs.cancel_join_thread()
            for p in self.procs:
                if p.is_alive():
                    p.terminate()
        else:
            for _ in self.procs:
                self.jobs.put(None)
        for p in self.procs:
            p.join(8 if abort else 60)
            if p.is_alive():
                p.kill()
                p.join()
        self.jobs.close()
        self.done.close()
        if not abort and any(p.exitcode for p in self.procs):
            raise RuntimeError("worker failed on shutdown")

    def __enter__(self):
        return self

    def __exit__(self, cls, *_):
        self.close(abort=cls is not None)


def main():
    ap = argparse.ArgumentParser(description="Multi-GPU / multi-worker frozen evaluation runner.")
    ap.add_argument("--gpus", type=int, nargs="+", default=[0])
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cores", help="Optional Linux CPU affinity groups separated by /, cores by commas")
    ap.add_argument("--models", nargs="+", help="Explicit model specs ('policy:PATH' or 'mortal:PATH')")
    ap.add_argument("--v9-dir", type=Path, help="Optional v9 snapshot directory for default benchmark roster")
    ap.add_argument("--walls", type=int, nargs="+", default=[140, 560])
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--bundle", type=int, default=1, help="combine consecutive whole chunks in one task")
    ap.add_argument(
        "--split",
        type=int,
        default=1,
        help="split each chunk while preserving the exact seat and wall schedule",
    )
    ap.add_argument("--start", type=int, default=849000000)
    ap.add_argument("--original", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.split < 1 or args.chunks < 1 or min(args.walls) < args.split:
        ap.error("each output task must contain at least one wall")
    if args.bundle < 1 or args.chunks % args.bundle or (args.bundle > 1 and args.split > 1):
        ap.error("--bundle must divide --chunks and cannot be combined with --split")
    t = time.monotonic()
    if __package__:
        from .accelerate import ROOT
        from .scale import roster, schedule
    else:
        from accelerate import ROOT
        from scale import roster, schedule
    models = args.models or roster(ROOT, v9_dir=args.v9_dir)
    groups = parse_core_groups(args.cores)
    log(dict(event="config", config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}))
    with Fleet(models, args.out, args.gpus, args.per_gpu, args.threads, groups, args.original) as fleet:
        for i, n in enumerate(args.walls):
            # Same benchmark prefix on every pass; use new seeds for actual games.
            def batches():
                for j in range(0, args.chunks, args.bundle):
                    seats, seeds = [], []
                    for z in range(j, j + args.bundle):
                        tables, walls = schedule(len(models), n, args.start + z * n)
                        seats.extend(tables)
                        seeds.extend(walls)
                    count = n * args.bundle
                    for k in range(args.split):
                        lo = 4 * (count * k // args.split)
                        hi = 4 * (count * (k + 1) // args.split)
                        yield seats[lo:hi], seeds[lo:hi]

            fleet.run(batches())
            if i == 0:
                log(dict(event="cold", seconds=time.monotonic() - t))
    log(dict(event="total", seconds=time.monotonic() - t))


if __name__ == "__main__":
    main()
