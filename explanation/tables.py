"""Common-wall full-hanchan arena generator and pure-efficiency baselines.

Pure-efficiency baselines:
- `sp` (sp_menzen): Closed-hand single-player efficiency maximizing SPCalculator EV
  (tie-broken by win_prob, required outs, non-aka, tile id). Always takes legal agari
  and riichi; passes all chi/pon/daiminkan calls so closed-hand DP optimality is preserved.
- `sp_win`: Same closed-hand baseline maximizing win_prob first, then EV.
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common import (
    BASE,
    ROOT,
    SP_EV_ROW,
    SP_MAX_EV_ROW,
    SP_REQ_START,
    SP_WIN_ROW,
    load_libriichi,
    read,
    save,
)

KEY = 0x6578706C


def discard_values(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (ev[37], win[37], outs[37]) from v4 SPCalculator rows."""
    win = obs[SP_WIN_ROW]
    ev = obs[SP_EV_ROW] * obs[SP_MAX_EV_ROW, 0] * 100000.0
    # Required tiles for keeping/advancing shanten live in [SP_REQ_START : SP_REQ_START + 34].
    outs = obs[SP_REQ_START : SP_REQ_START + 34].sum(axis=1)
    return ev[BASE], win[BASE], outs[BASE]


def offense(obs: np.ndarray, mask: np.ndarray, objective: str = "ev") -> int:
    """Closed-hand pure-efficiency policy matching Efficiency.lean's single-player DP benchmark.

    - Always takes legal agari (43) and riichi (37).
    - Never calls chi/pon/daiminkan (passes via 45 when offered a claim) so closed-hand
      SPCalculator EV/win-rate optimality is not destroyed by mindless calling.
    - On discard turns, chooses the legal discard maximizing (ev, win, outs) or (win, ev, outs).
    """
    if mask[43]:
        return 43
    if mask[37]:
        return 37
    choices = np.flatnonzero(mask[:37])
    if choices.size:
        ev, win, outs = discard_values(obs)
        if objective == "win":
            return int(max(choices, key=lambda a: (win[a], ev[a], outs[a], a < 34, -a)))
        return int(max(choices, key=lambda a: (ev[a], win[a], outs[a], a < 34, -a)))
    if mask[45]:
        return 45
    if mask[44]:
        return 44
    return int(np.flatnonzero(mask)[0])


def fingerprint(obs: np.ndarray, mask: np.ndarray) -> str:
    h = hashlib.sha256(np.ascontiguousarray(obs, dtype=np.float32).tobytes())
    h.update(np.asarray(mask, dtype=bool).tobytes())
    return h.hexdigest()


class Engine:
    """Unified libriichi mortal-interface engine with deterministic intervention hook."""

    engine_type = "mortal"
    version = 4
    is_oracle = False
    enable_quick_eval = False
    enable_rule_based_agari_guard = False

    def __init__(self, name: str, delegate=None, target=None, objective: str = "ev"):
        self.name = name
        self.delegate = delegate
        # target: None, (fp, action), or dict[fp -> action]
        if target is None:
            self.targets = {}
        elif isinstance(target, dict):
            self.targets = dict(target)
        else:
            self.targets = {target[0]: target[1]}
        self.objective = objective
        self.hits = 0
        if delegate is not None:
            self.version = delegate.version
            self.enable_quick_eval = getattr(delegate, "enable_quick_eval", False)
            self.enable_rule_based_agari_guard = getattr(delegate, "enable_rule_based_agari_guard", False)

    def react_batch(self, obs, masks, invisible):
        if self.delegate is not None:
            actions, qs, legal, greedy = self.delegate.react_batch(obs, masks, invisible)
            actions = list(actions)
        else:
            actions = [int(offense(np.asarray(o), np.asarray(m), self.objective)) for o, m in zip(obs, masks)]
            legal = np.asarray(masks).tolist()
            qs = np.zeros((len(actions), 46)).tolist()
            greedy = [True] * len(actions)
        if self.targets:
            for i, (o, m) in enumerate(zip(obs, masks)):
                fp = fingerprint(np.asarray(o), np.asarray(m))
                if fp in self.targets:
                    a = int(self.targets[fp])
                    if not m[a]:
                        raise ValueError(f"Illegal intervention action {a} at {fp[:12]}")
                    actions[i] = a
                    self.hits += 1
        return actions, qs, legal, greedy


def resolve_spec_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def engines(specs: dict[str, str], device: str) -> dict[str, Engine]:
    result = {}
    for name, spec in specs.items():
        if spec == "sp":
            result[name] = Engine(name, None, objective="ev")
        elif spec == "sp_win":
            result[name] = Engine(name, None, objective="win")
        elif spec.startswith("reader:"):
            from reader import RiskAwareReader
            path = resolve_spec_path(spec.split(":", 1)[1])
            result[name] = Engine(name, RiskAwareReader(path, device, name))
        else:
            import torch
            from mjselfplay.evaluate import make_engine
            kind, path_str = spec.split(":", 1)
            model = make_engine(f"{kind}:{resolve_spec_path(path_str).resolve()}", torch.device(device), name)
            result[name] = Engine(name, model)
    return result


def spec_hashes(specs: dict[str, str]) -> dict[str, str]:
    hashes = {}
    for name, spec in specs.items():
        if spec in ("sp", "sp_win"):
            hashes[name] = spec
            continue
        path = resolve_spec_path(spec.split(":", 1)[1])
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if spec.startswith("reader:"):
            rcfg = read(path)
            raw_m = str(rcfg.get("model", "")).strip()
            if raw_m.lower() not in ("", "none", "null", "sp"):
                mp = Path(raw_m)
                dep = mp if mp.is_absolute() else ((path.parent / mp) if (path.parent / mp).is_file() else (ROOT / mp))
                hashes[f"{name}/model"] = hashlib.sha256(dep.read_bytes()).hexdigest()
            raw_c = str(rcfg.get("call_policy", "")).strip()
            if raw_c:
                c_str = raw_c.split(":", 1)[1] if ":" in raw_c else raw_c
                cp = Path(c_str)
                cdep = cp if cp.is_absolute() else ((path.parent / cp) if (path.parent / cp).is_file() else (ROOT / cp))
                hashes[f"{name}/call_policy"] = hashlib.sha256(cdep.read_bytes()).hexdigest()
    return hashes


def generate_seeds(cfg, out, seeds, device):
    if device.startswith("cuda:"):
        import torch

        torch.cuda.set_device(device)
    bots = engines(cfg["engines"], device)
    names = list(bots)
    table = load_libriichi().arena.Table(log_dir=str(out.resolve()))

    for seed in seeds:
        part = out / f"{seed}.json"
        rows, seats, logs = [], [], []
        for arm, roles in cfg["tables"].items():
            if len(roles) != 4:
                raise ValueError(f"Lineup {arm} must specify 4 roles")
            for rotation in range(4):
                lineup = roles[rotation:] + roles[:rotation]
                log = f"{seed}_{arm}_{rotation}.json.gz"
                rows.append(dict(seed=seed, arm=arm, rotation=rotation, seats=lineup, log=log))
                seats.append([names.index(x) for x in lineup])
                logs.append(log)
        scores = table.play(list(bots.values()), seats, [(seed, KEY)] * len(rows), logs)
        if len(scores) != len(rows):
            raise RuntimeError(f"Incomplete seed block {seed}")
        for row, (points, ranks) in zip(rows, scores):
            row.update(scores=list(points), ranks=list(ranks))
        save(part, rows)


def seed_complete(out, seed, game_count):
    part = out / f"{seed}.json"
    if not part.exists():
        return False
    rows = read(part)
    return len(rows) == game_count and all((out / row["log"]).is_file() for row in rows)


def generate(args):
    cfg = read(args.config)
    manifest = dict(
        config=cfg,
        key=KEY,
        start=args.start,
        seeds=args.seeds,
        hashes=spec_hashes(cfg["engines"]),
    )
    mpath = args.out / "manifest.json"
    if mpath.exists() and read(mpath) != manifest:
        raise ValueError("Output directory belongs to a different experiment manifest")
    save(mpath, manifest)

    game_count = 4 * len(cfg["tables"])
    pending = [
        seed for seed in range(args.start, args.start + args.seeds)
        if not seed_complete(args.out, seed, game_count)
    ]
    if not pending:
        return
    devices = ((args.devices or [args.device]) * args.workers_per_device)[:len(pending)]
    if len(devices) == 1:
        generate_seeds(cfg, args.out, pending, devices[0])
        return

    with ProcessPoolExecutor(len(devices), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [
            pool.submit(generate_seeds, cfg, args.out, pending[index::len(devices)], device)
            for index, device in enumerate(devices)
        ]
        for future in futures:
            future.result()


def games(folder: Path | str):
    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    for seed in range(manifest["start"], manifest["start"] + manifest["seeds"]):
        yield from read(folder / f"{seed}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--seeds", type=int, required=True)
    devices = p.add_mutually_exclusive_group()
    devices.add_argument("--device", default="cpu")
    devices.add_argument("--devices", nargs="+", help="Devices that share the seed blocks")
    p.add_argument("--workers-per-device", type=int, default=1)
    args = p.parse_args()
    if args.workers_per_device < 1:
        p.error("--workers-per-device must be positive")
    generate(args)
