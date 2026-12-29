"""五模型池第 150 轮循环赛，由 v21_pool_elo/run.py 改来。用法: python run.py main | check | time
main 可中断重跑，已完成的批自动跳过。建 PAUSE 文件，或有别人的程序用显卡时，不再派新批。"""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("MAQUE_ROOT", HERE.parents[1]))
SPB = Path(os.getenv("SPB_DIR", ROOT / "tournament/sp_batch"))
OUT = Path(os.getenv("ELO_OUT", ROOT / "explanation/runs/pool_elo150_20261227"))
POOL = Path(os.getenv("POOL_DIR", ROOT / "train/runs/league/snapshots"))
LAST = int(os.getenv("POOL_LAST", "150"))  # 训练没完时可用较早的快照代替第 150 轮做检查
sys.path[:0] = [str(HERE), str(SPB)]
import schedule as S  # noqa: E402

REF = {
    "it240": "policy:models/policy/it240.pt",
    "saint3": "policy:models/policy/saint3_it200.pt",
    "rl_v1": "policy:models/policy/rl_v1_20261019.pt",
    "danny_bestpoint": "mortal:models/baselines/danny_bestpoint/model_bestpoint_danny.pth",
}


def spec(name):
    if name in REF:
        kind, p = REF[name].split(":")
        p = ROOT / p
        if not p.is_file():
            fallback = {"it240": "policy/rl_it240_20261124.pt", "saint3": "policy/saint3_it200_20261124.pt",
                        "danny_bestpoint": "baselines/m_deep/model_bestpoint_danny.pth"}
            if name in fallback:
                p = ROOT / "models" / fallback[name]
    else:
        n, r = name.split("@"); kind, p = "policy", POOL / n / f"it{LAST if r == '150' else int(r):05d}.pt"
        round_id = LAST if r == "150" else int(r)
        if not p.is_file() and round_id in (35, 150):
            folder = "pool_r150_20261227" if round_id == 150 else "pool_r35_20261225"
            p = ROOT / "models/policy" / folder / f"{n}.pt"
    if not p.is_file():
        raise FileNotFoundError(p)
    return f"{kind}:{p}"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hold():
    if (OUT / "PAUSE").exists():
        return "PAUSE"
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    for pid in q.stdout.split():
        try:
            if os.stat(f"/proc/{pid}").st_uid != os.getuid():
                return f"foreign pid {pid}"
        except (FileNotFoundError, ValueError):
            pass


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
    return Fleet(models, OUT / name, original=original, **fleet_options(default="auto", threads=6))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = [spec(n) for n in S.NAMES]
    cfg = dict(names=S.NAMES, last=LAST, batches=S.BATCHES, walls_per_batch=S.WALLS, origin=S.ORIGIN, key=S.KEY, seed=S.SEED,
               sha256={n: sha(m.split(":", 1)[1]) for n, m in zip(S.NAMES, models)},
               code={p.name: sha(p) for p in (*(HERE / x for x in ("schedule.py", "fleet.py", "scale.py")),
                                              *(SPB / x for x in ("arena.py", "accelerate.py", "fast.so", "dp3.so")))},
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
    """原引擎与快版逐场对照，14 个模型都上场，用工程种子。"""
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
