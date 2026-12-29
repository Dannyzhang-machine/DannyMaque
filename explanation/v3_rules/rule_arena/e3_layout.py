"""E3 wall, seat and block conventions shared by the CLI tools."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
V2 = V3.parent / "v2"
sys.dont_write_bytecode = True  # Keep imported v2 and training source trees read-only.
sys.path.insert(0, str(V2))
from settings import SEED

RESULTS = V3 / "results/E3"
D1 = V2 / "results/D1/parts"
REPORT = V3.parents[1] / "paper/data_summaries/20261204_rules_games/E3_rule_variants"
NAMES = ("it240", "saint3", "S42", "pi0", "Clone_Furo", "Clone_Menzen")
VARIANTS = ("standard", "shared", "double", "east")
PRIORITY = ("shared", "double", "east", "standard")
FIRST = ("standard", "it240", "S42", 0)
WALLS = 100
BLOCK = 25
D1_BLOCK = 10


def blocks():
    for base in NAMES:
        for opp in NAMES:
            for start in range(0, WALLS, BLOCK):
                yield base, opp, start


def part(parts, base, opp, start):
    return parts / f"{base}__{opp}" / f"{start:04d}.npz"


def focal(array):
    seats = np.arange(4)
    return array[:, seats, seats]


def read_span(parts, base, opp, start, stop, block, fields):
    """Read identical [start, stop) walls even when E3 and D1 boundaries differ."""
    chunks = {key: [] for key in fields}
    for offset in range(start // block * block, stop, block):
        path = part(parts, base, opp, offset)
        with np.load(path, allow_pickle=False) as pack:
            expected = SEED + np.arange(offset, offset + block)
            if not np.array_equal(pack["seeds"], expected):
                raise ValueError(f"Wrong wall IDs in {path}")
            lo, hi = max(start - offset, 0), min(stop - offset, block)
            for key in fields:
                values = pack[key]
                if key == "style_keys":
                    if chunks[key] and not np.array_equal(chunks[key][0], values):
                        raise ValueError(f"Style columns changed in {path}")
                    chunks[key].append(values)
                else:
                    if len(values) != block:
                        raise ValueError(f"Invalid {key} length in {path}")
                    chunks[key].append(values[lo:hi])
    return {key: seq[0] if key == "style_keys" else np.concatenate(seq)
            for key, seq in chunks.items()}
