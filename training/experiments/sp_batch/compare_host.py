"""Validate identical schedules and game records across different GPU partitions."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def read_rows(paths):
    chunks = [read(p) for p in paths]
    return {k: [item for c in chunks for item in c[k]] for k in ("seats", "seeds", "responses")}


def compare(root, modes, large=None):
    ref = read_rows(root / f"orig{i}.140.json" for i in range(2))
    cold = read(root / "cold.json")
    print("original", cold)
    first = None
    models = None
    for mode in modes:
        d = root / mode
        cfg = read(d / "config.json")
        if models is None:
            models = cfg["models"]
        if models != cfg["models"]:
            raise ValueError("model order changed")
        for i in range(2):
            old = json.loads((root / f"orig{i}.log").read_text().splitlines()[0])
            if old["models"] != models:
                raise ValueError("original model order differs")
        rounds = []
        idx = 0
        for line in (root / f"{mode}.log").read_text().splitlines():
            if not line.startswith("{"):
                continue
            item = json.loads(line)
            if item["event"] == "cold":
                print(mode, "cold including models", item["seconds"])
            if item["event"] != "round":
                continue
            rows = read_rows(d / f"{j:05d}.json" for j in range(idx, idx + item["batches"]))
            idx += item["batches"]
            if any(len(v) != item["games"] for v in rows.values()):
                raise ValueError(f"{mode} incomplete")
            if not rounds and rows != ref:
                raise ValueError(f"{mode} differs from original")
            if first is not None and rows != first[len(rounds)]:
                raise ValueError(f"{mode} differs from first mode")
            rounds.append(rows)
            print(mode, item)
        if not rounds or (first is not None and len(rounds) != len(first)):
            raise ValueError(f"{mode} incomplete rounds")
        if first is None:
            first = rounds
    if large:
        expanded = root / large
        if read(expanded / "config.json")["models"] != models:
            raise ValueError("large pool model order differs")
        rows = read_rows(sorted(expanded.glob("[0-9]*.json")))
        n = len(first[-1]["seeds"])
        if any(len(v) != 2 * n for v in rows.values()):
            raise ValueError(f"{large} incomplete")
        if {k: v[:n] for k, v in rows.items()} != first[-1]:
            raise ValueError(f"{large} does not preserve the prefix of {n} games")
        print(large, "matched prefix", n, "games")
    print("Matched all shared inputs and outputs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("modes", nargs="+")
    p.add_argument("--large", help="optional double-size output with the same first half")
    args = p.parse_args()
    compare(args.root, args.modes, args.large)
