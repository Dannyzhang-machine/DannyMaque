"""Match corresponding raw play_with_stats responses and report throughput."""
import argparse
import json
import hashlib
from pathlib import Path


def read(prefix):
    lines = Path(prefix + ".log").read_text().splitlines()
    records = [json.loads(x) for x in lines if x.startswith("{")]
    meta, *samples = records
    if not samples or len(samples) != meta["args"]["repeat"]:
        raise ValueError(f"Unfinished measurement: {prefix}")
    for i, row in enumerate(samples):
        data = Path(f"{prefix}.{i}.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Damaged or mismatched output for {prefix}.{i}")
        if len(json.loads(data)) != row["games"]:
            raise ValueError("Wrong number of games")
    return meta, samples


def compare(base, variant):
    ref_meta, ref = read(base)
    meta, runs = read(variant)
    if ref_meta["model"] != meta["model"] or len(ref) != len(runs):
        raise ValueError("Mismatch in roster or repetitions")
    for i, (a, b) in enumerate(zip(ref, runs)):
        if (a["games"], a["start"]) != (b["games"], b["start"]):
            raise ValueError(f"Mismatch in schedule at block {i}")
        if a["sha256"] != b["sha256"]:
            old = json.loads(Path(f"{base}.{i}.json").read_bytes())
            new = json.loads(Path(f"{variant}.{i}.json").read_bytes())
            indices = [j for j, (x, y) in enumerate(zip(old, new)) if x != y]
            raise ValueError(f"{len(indices)} games differ at block {i}: {indices[:10]}")
    sec0 = sum(r["sec"] for r in ref)
    sec1 = sum(r["sec"] for r in runs)
    cpu0 = sum(r["cpu"] for r in ref)
    cpu1 = sum(r["cpu"] for r in runs)
    games = sum(r["games"] for r in ref)
    return dict(
        base=base, variant=variant, matches=games, seconds=[sec0, sec1],
        cpu_seconds=[cpu0, cpu1], throughput=[games / sec0, games / sec1],
        speedup=sec0 / sec1, cpu_saving=1 - cpu1 / cpu0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base")
    p.add_argument("variant")
    a = p.parse_args()
    print(json.dumps(compare(a.base, a.variant)))
