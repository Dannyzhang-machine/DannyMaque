"""Four+ frozen policies, one stats-only Table call per batch, no game-log writes."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

if __package__:
    from .accelerate import NATIVE, RL, ROOT as root
else:
    from accelerate import NATIVE, RL, ROOT as root

sys.path.insert(0, str(RL))
os.environ.setdefault("MJ_FAST_EVAL", "1")
import mjselfplay
import torch
from mjselfplay.evaluate import make_engine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lib", default="")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--walls", type=int, default=16)
    p.add_argument("--start", type=int, default=847000000)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--full", action="store_true")
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--panel", action="store_true", help="add v9 rule-sweep lines from --v9-dir")
    p.add_argument("--v9-dir", type=Path, help="v9 runs directory (default: $MAQUE_V9_RUNS or runs/v9)")
    p.add_argument("--models", nargs="+", help="explicit model specs ('policy:PATH' or 'mortal:PATH')")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--sp", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--save")
    args = p.parse_args()
    if args.sp or args.verify:
        if not args.lib:
            args.lib = str(NATIVE)
    if args.walls < 1 or args.repeat < 1 or args.warm < 0 or args.start < 10000:
        p.error("positive walls/repeat, nonnegative warm and start >= 10000 required")
    if args.profile and (not args.sp or args.verify):
        p.error("--profile requires --sp without --verify")
    if args.full and (args.sp or args.verify):
        p.error("SP mode needs greedy actions-only agents")
    if args.lib:
        import importlib.util

        spec = importlib.util.spec_from_file_location("libriichi", str(Path(args.lib).resolve()))
        native = importlib.util.module_from_spec(spec)
        sys.modules["libriichi"] = native
        spec.loader.exec_module(native)
    native = mjselfplay.load_libriichi()
    torch.set_num_threads(1)
    dev = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(dev)
    if args.models:
        names = list(args.models)
    else:
        names = [
            "policy:" + str(root / "models/policy" / f)
            for f in (
                "pi0_bc_20261016.pt",
                "rl_v1_20261019.pt",
                "rl_it240_20261124.pt",
                "saint3_it200_20261124.pt",
            )
        ]
        for k, name in ((2, "it240.pt"), (3, "saint3_it200.pt")):
            if not Path(names[k].split(":", 1)[1]).exists():
                names[k] = "policy:" + str(root / "models/policy" / name)
        if args.mixed:
            names[1] = "mortal:" + str(root / "models/baselines/mortal_community/mortal_582500.pth")
            names[3] = "mortal:" + str(root / "models/baselines/m_deep/model_bestpoint_danny.pth")
        if args.panel:
            v9 = args.v9_dir or Path(os.getenv("MAQUE_V9_RUNS", root / "runs" / "v9"))
            lines = sorted(x for x in v9.glob("L*/snapshots/it00200.pt"))
            if not lines:
                raise ValueError(f"panel needs v9 snapshot lines under {v9}")
            names += ["policy:" + str(x) for x in lines]
    counters = Counter()
    fast = None
    if args.sp or args.verify:
        if __package__:
            from .arena import FrozenArena
        else:
            from arena import FrozenArena

        fast = FrozenArena(names, args.gpu, verify=args.verify, profile=args.profile)
        engines = fast.engines
        batch = fast.batch
    else:
        engines = [make_engine(n, dev, "player" + str(i)) for i, n in enumerate(names)]

    def timed(fn):
        def cb(obs, masks, *inv):
            t = time.perf_counter()
            ret = fn(obs, masks, *inv)
            counters["inference_s"] += time.perf_counter() - t
            counters["rows"] += len(obs)
            counters["calls"] += 1
            return ret

        return cb

    for e in engines:
        e.branch_actions_only = not args.full
        if args.trace and not hasattr(e, "react_sp"):
            e.react_actions = timed(e.react_actions)
            e.react_batch = timed(e.react_batch)
    table = native.arena.Table()
    lineups = list(combinations(range(len(names)), 4))

    def play(w, start):
        seats = [
            [lineups[j % len(lineups)][(i + r) % 4] for i in range(4)]
            for j in range(w)
            for r in range(4)
        ]
        seeds = [(start + i, 0x53704231) for i in range(w) for _ in range(4)]
        if fast is not None:
            return fast.play_with_stats(seats, seeds)
        return table.play_with_stats(engines, seats, seeds)

    print(
        json.dumps(
            dict(
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                model=names,
                lib=native.__file__,
                gpu=torch.cuda.get_device_name(dev),
                env={k: v for k, v in os.environ.items() if k.startswith(("MJ_", "SPB_", "RAYON_"))},
                torch=torch.__version__,
                cuda=torch.version.cuda,
                sp_config=dict(
                    precast=batch.precast,
                    shared_stream=batch.single_stream,
                    policy_pack=batch.policy_pack,
                )
                if fast
                else None,
            )
        ),
        flush=True,
    )
    if args.warm:
        play(args.warm, args.start - 10000)
    for it in range(args.repeat):
        counters.clear()
        if args.sp or args.verify:
            batch.stats.clear()
            batch.count = [0] * 4
        start = args.start + it * args.walls
        t = time.perf_counter()
        cpu = time.process_time()
        res = play(args.walls, start)
        sec = time.perf_counter() - t
        cs = time.process_time() - cpu
        if args.verify:
            print("verified rows, low, high, nodes", batch.count, flush=True)
        if args.profile:
            print("GPU streams", dict(batch.stats), flush=True)
        raw = json.dumps(res, default=list, separators=(",", ":")).encode()
        if args.save:
            Path(args.save + f".{it}.json").write_bytes(raw)
        print(
            json.dumps(
                dict(
                    start=start,
                    games=len(res),
                    hands=sum(x[2] for x in res),
                    sec=sec,
                    cpu=cs,
                    gps=len(res) / sec,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    **counters,
                )
            ),
            flush=True,
        )

    if fast is not None:
        fast.close()


if __name__ == "__main__":
    main()
