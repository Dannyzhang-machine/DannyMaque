"""Read and verify paired D1 wall blocks. Run directly for the bounds regression."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "4"

import numpy as np

RULES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RULES))
from common import kappa

SUMMARIES = RULES.parents[1] / "paper" / "data_summaries"
D1 = RULES / "data"
OUTPUT = SUMMARIES / "20261204_rules_games"
SEED = 2026112900
N_WALLS = 200
STRONG = ["it240", "saint3", "rl_v1", "pi0", "S42", "Clone_Furo", "Clone_Menzen"]


def read_d1(directory=D1, fields=("ranks", "scores", "saint3")):
    directory = Path(directory)
    packed = directory if directory.is_file() else directory / "D1_all.npz"
    if packed.is_file():
        with np.load(packed, allow_pickle=False) as archive:
            names = archive["names"].tolist()
            if not np.array_equal(archive["seeds"], SEED + np.arange(N_WALLS)):
                raise ValueError("Misaligned packed wall seeds")
            data = {field: archive[field] for field in fields}
    else:
        names = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["names"]
        data = read_blocks(directory, names, fields)
    if len(names) != 10 or len(set(names)) != 10:
        raise ValueError("D1 must contain ten distinct strategy names")
    if any(a.shape != (10, 10, N_WALLS, 4, 4) for a in data.values()):
        raise ValueError("Unexpected D1 array shape")
    if "ranks" in data and not (np.sort(data["ranks"], axis=-1) == np.arange(4)).all():
        raise ValueError("Invalid D1 ranks")
    return names, data


def read_blocks(directory, names, fields):
    data = {}
    for i, base in enumerate(names):
        for j, opp in enumerate(names):
            folder = directory / "parts" / f"{base}__{opp}"
            for start in range(0, N_WALLS, 10):
                path = folder / f"{start:04d}.npz"
                with np.load(path, allow_pickle=False) as block:
                    expected = np.arange(SEED + start, SEED + start + 10)
                    if not np.array_equal(block["seeds"], expected):
                        raise ValueError(f"Misaligned wall seeds in {path}")
                    for field in fields:
                        values = block[field]
                        if values.shape != (10, 4, 4):
                            raise ValueError(f"Unexpected shape for {field} in {path}")
                        if field not in data:
                            data[field] = np.empty((10, 10, N_WALLS, 4, 4), values.dtype)
                        data[field][i, j, start:start + 10] = values
    return data


def subsets(names):
    return dict(all10=list(range(len(names))),
                nonrandom9=[k for k, name in enumerate(names) if name != "random"],
                strong7=[names.index(name) for name in STRONG])


def regression(names, ranks):
    v = 1.5 - ranks.diagonal(axis1=-2, axis2=-1).mean(axis=-1)
    m, b = kappa.wall_matrices(v, kappa.wall_weights(N_WALLS))
    reference = json.loads((D1 / "bounds_summary.json").read_text(
        encoding="utf-8"))["D1_kappa"]
    results = {}
    for label, idx in subsets(names).items():
        result = kappa.summarize(m, b, idx)
        target = reference[label]
        if round(result["kappa_rms"], 4) != target["kappa_rms"]:
            raise ValueError(f"{label} regression failed: {result['kappa_rms']}")
        p = target.get("p_rms_vs_zero_interaction")
        if p is not None and abs(result["p_rms"] - p) > .01:
            raise ValueError(f"{label} p_rms regression failed: {result['p_rms']}")
        results[label] = {k: result[k] for k in ("kappa_rms", "p_rms")}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d1", "--input", type=Path, default=D1)
    start = perf_counter()
    names, data = read_d1(parser.parse_args().d1, ("ranks",))
    print(json.dumps(regression(names, data["ranks"]), indent=2))
    print(f"BOOT=10000  seconds={perf_counter()-start:.2f}")
