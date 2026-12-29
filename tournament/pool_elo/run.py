"""13-policy round-robin tournament for the 5-rule merged-league pool. Usage: python run.py main | check
`main` is resumable (completed batches are identified by wall seed and skipped).
Create `OUT/PAUSE` to pause dispatching new batches cleanly."""
import hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("MAQUE_ROOT", HERE.parents[1]))
SPB = Path(os.getenv("SPB_DIR", ROOT / "tournament/sp_batch"))
OUT = Path(os.getenv("ELO_OUT", ROOT / "runs/pool_elo"))
POOL = Path(os.getenv("POOL_DIR", ROOT / "runs/league_a/snapshots"))
ROUND = int(os.getenv("POOL_ROUND", "35"))
sys.path[:0] = [str(HERE), str(SPB)]
import schedule as S  # noqa: E402

REF = {
    "it240": ("policy", ("models/policy/rl_it240_20261124.pt", "models/policy/it240.pt")),
    "saint3": ("policy", ("models/policy/saint3_it200_20261124.pt", "models/policy/saint3_it200.pt")),
    "pi0": ("policy", ("models/policy/pi0_bc_20261016.pt",)),
    "rl_v1": ("policy", ("models/policy/rl_v1_20261019.pt",)),
    "M-DQN": ("mortal", ("models/baselines/mortal_community/mortal_582500.pth",)),
    "M-Deep": ("mortal", ("models/baselines/m_deep/model_bestpoint_danny.pth", "models/baselines/danny_bestpoint/model_bestpoint_danny.pth")),
    "M-CQL": ("mortal", ("models/baselines/mortal_s42/s42-inference.pth",)),
    "M-Unseen": ("mortal", ("models/baselines/mortal_298k/mortal_298k.pth",)),
}


def spec(name):
    if name in REF:
        kind, rels = REF[name]
        for rel in rels:
            p = ROOT / rel
            if p.exists():
                return f"{kind}:{p}"
        raise FileNotFoundError(f"{name}: tried {[str(ROOT / r) for r in rels]}")
    candidates = [
        POOL / name / f"it{ROUND:05d}.pt",
    ]
    folder = {35: "pool_r35_20261225", 150: "pool_r150_20261227"}.get(ROUND)
    if folder:
        candidates.append(ROOT / "models/policy" / folder / f"{name}.pt")
    for p in candidates:
        if p.exists():
            return f"policy:{p}"
    raise FileNotFoundError(f"{name}: tried {[str(c) for c in candidates]}")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hold():
    if (OUT / "PAUSE").exists():
        return "PAUSE"
    return None


def valid(d, seats, seeds):
    return (d["seats"] == seats and [tuple(x) for x in d["seeds"]] == seeds and len(d["responses"]) == len(seats)
            and all(sum(r[0]) <= 100000 and sorted(r[1]) == [0, 1, 2, 3] for r in d["responses"]))


def finished():
    done = {}
    for p in sorted(OUT.glob("raw/*/[0-9]*.json")):
        d = json.loads(p.read_bytes())
        b = (d["seeds"][0][0] - S.ORIGIN) // S.WALLS
        assert valid(d, *S.batch(b)), p
        assert b not in done, (p, done[b])
        done[b] = p
    return done


def fleet(models, name, original=False):
    from fleet import Fleet
    from worker_config import fleet_options
    return Fleet(models, OUT / name, original=original, **fleet_options())


def _code_hashes():
    files = [HERE / "schedule.py", *(SPB / x for x in ("fleet.py", "scale.py", "arena.py", "accelerate.py"))]
    for ext in ("fast.so", "fast.pyd", "dp3.so", "dp3.dll"):
        if (SPB / ext).exists():
            files.append(SPB / ext)
    return {p.name: sha(p) for p in files}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = [spec(n) for n in S.NAMES]
    cfg = dict(names=S.NAMES, round=ROUND, batches=S.BATCHES, walls_per_batch=S.WALLS, origin=S.ORIGIN, key=S.KEY, seed=S.SEED,
               sha256={n: sha(m.split(":", 1)[1]) for n, m in zip(S.NAMES, models)},
               code=_code_hashes(),
               responses="[scores, zero-based ranks, rounds, draws, per-seat stats]")
    path = OUT / "config.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == cfg, "config changed"
    else:
        path.write_text(json.dumps(cfg, indent=1))
    done = finished()
    todo = [b for b in range(S.BATCHES) if b not in done]
    print(time.ctime(), "done", len(done), "todo", len(todo), flush=True)

    def stream():
        for b in todo:
            said = None
            while why := hold():
                if why != said:
                    print(time.ctime(), "waiting:", why, flush=True)
                said = why
                time.sleep(30)
            print(time.ctime(), "queue batch", b, flush=True)
            yield S.batch(b)

    if todo:
        (OUT / "raw").mkdir(exist_ok=True)
        with fleet(models, "raw/" + time.strftime("%m%d_%H%M%S")) as f:
            f.run(stream())
    done = finished()
    assert len(done) == S.BATCHES
    (OUT / "DONE").write_text(f"{time.ctime()} batches {len(done)} games {len(done) * S.WALLS * 4}\n")
    print(time.ctime(), "ALL DONE", flush=True)


def check():
    """原引擎与快版逐场对照，13 个模型都上场，用工程种子。"""
    import random
    rng, models, seats, seeds = random.Random(1), [spec(n) for n in S.NAMES], [], []
    for w in range(120):
        row = rng.sample(range(len(models)), 4)
        for k in range(4):
            seats.append(row[k:] + row[:k]); seeds.append((854_000_000 + w, 0x53504232))
    parts = [(seats[:240], seeds[:240]), (seats[240:], seeds[240:])]
    got, tag0 = {}, time.strftime("%H%M%S")
    for tag, original in (("fast", False), ("orig", True)):
        with fleet(models, f"check/{tag0}_{tag}", original) as f:
            f.run(iter(parts))
        got[tag] = [json.loads((OUT / f"check/{tag0}_{tag}/{i:05d}.json").read_bytes())["responses"] for i in (0, 1)]
    same = sum(a == b for x, y in zip(got["orig"], got["fast"]) for a, b in zip(x, y))
    print("CHECK identical", same, "of", len(seats), flush=True)
    assert same == len(seats)


if __name__ == "__main__":
    dict(main=main, check=check)[sys.argv[1]]()
