"""Compare all raw v16 fields except timing, plus the uncompressed source logs."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np


def compare(reference, trial):
    files = sorted(reference.glob("[0-9]*.npz"))
    if not files or [x.name for x in files] != sorted(x.name for x in trial.glob("[0-9]*.npz")):
        raise ValueError("missing or extra blocks")
    games = jobs = 0
    for path in files:
        with np.load(path) as a, np.load(trial / path.name) as b:
            if set(a.files) != set(b.files) or int(b["errors"]):
                raise ValueError(f"{path.name} incomplete")
            for k in a.files:
                if k != "times":
                    np.testing.assert_array_equal(a[k], b[k], err_msg=f"{path.name} {k}", strict=True)
            chosen = b["cand"] if "cand" in b else b["mask"]
            jobs += int(chosen.sum()) * np.prod(b["score"].shape[2:4]).item()
            folder = f"logs_{path.stem}"
            logs = sorted((reference / folder).iterdir())
            if len(logs) != int(b["games"]) or len(list((trial / folder).iterdir())) != len(logs):
                raise ValueError(f"{folder} missing game logs")
            for game in logs:
                with gzip.open(game) as left, gzip.open(trial / folder / game.name) as right:
                    if left.read() != right.read():
                        raise AssertionError(f"{game.name} game log changed")
            games += len(logs)
    print(json.dumps(dict(matched_blocks=len(files), matched_games=games, matched_jobs=jobs)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("trial", type=Path)
    args = p.parse_args()
    compare(args.reference, args.trial)
