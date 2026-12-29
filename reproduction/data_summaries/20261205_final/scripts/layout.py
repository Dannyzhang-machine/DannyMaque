"""F final batch: strategies, lineups, block layout and job order (see docs/design/F_final_12h_spec.md)."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXPL = HERE.parent
V2 = EXPL / "v2"
ROOT = EXPL.parent
sys.dont_write_bytecode = True  # keep v2 and training trees untouched
for p in (str(V2), str(EXPL)):
    if p not in sys.path:
        sys.path.insert(0, p)
from settings import KEY, SEED, SPECS as D1_SPECS  # noqa: E402

RESULTS = HERE / "results"
D1_PARTS = V2 / "results/D1/parts"
REPORT = ROOT / "reproduction/data_summaries/20261205_final"

OLD7 = ["it240", "saint3", "rl_v1", "pi0", "S42", "Clone_Furo", "Clone_Menzen"]
NEW3 = ["m298k", "m582500", "MortalC"]
NAMES = OLD7 + NEW3
SPECS = {**{k: D1_SPECS[k] for k in OLD7},
         "m298k": "mortal:" + str(ROOT / "models/baselines/mortal_298k/mortal_298k.pth"),
         "m582500": "mortal:" + str(ROOT / "models/baselines/mortal_community/mortal_582500.pth"),
         "MortalC": "mortal:" + str(ROOT / "software/Model/checkpoint/model_bestpoint_danny.pth")}
# Every 'mortal:' checkpoint is Mortal v4 with no pi0 ancestor; the other six descend from pi0 / human BC.
MORTAL_FAMILY = ["S42", "m298k", "m582500", "MortalC"]
PI0_FAMILY = [n for n in NAMES if n not in MORTAL_FAMILY]

BLOCK = 25          # walls per block (D1 used 10; boundaries are reconciled by wall id)
D1_BLOCK = 10
F1_WALLS = 200
LINEUP_SEED = 2026120501
PLAN = RESULTS / "plan.json"     # {"f2_lineups": 48|32|24, "f2_walls": 200|300}
LINEUPS = HERE / "lineups.json"


def f1_cells():
    return [(a, b) for a in NAMES for b in NAMES if a in NEW3 or b in NEW3]


def f1_jobs():
    return [("F1", a, b, s) for a, b in f1_cells() for s in range(0, F1_WALLS, BLOCK)]


def draw_lineups():
    """24 lineups with it240 + 24 from the other nine; >=60% with a Mortal-family member
    in every degrade prefix (24 / 32 / 48), enforced by rejecting whole draws."""
    rng = np.random.default_rng(LINEUP_SEED)
    others = [n for n in NAMES if n != "it240"]
    attempts = 0
    while True:
        attempts += 1
        groups = []
        for with_it in (True, False):
            seen, out = set(), []
            while len(out) < 24:
                pick = list(rng.choice(others, 3 if with_it else 4, replace=False))
                if with_it:
                    pick.append("it240")
                key = frozenset(pick)
                if key in seen:
                    continue
                seen.add(key)
                out.append([str(x) for x in rng.permutation(pick)])  # seat order, rotated cyclically
            groups.append(out)
        lineups = [x for pair in zip(*groups) for x in pair]   # alternate: with it240 / without
        ok = all(np.mean([any(m in L for m in MORTAL_FAMILY) for L in lineups[:k]]) >= .6
                 for k in (24, 32, 48))
        if ok:
            return lineups, attempts


def lineups():
    if not LINEUPS.is_file():
        ls, attempts = draw_lineups()
        LINEUPS.write_text(json.dumps(dict(seed=LINEUP_SEED, rejection_attempts=attempts,
                                           mortal_family=MORTAL_FAMILY, lineups=ls), indent=1) + "\n")
    return json.loads(LINEUPS.read_text())["lineups"]


def plan():
    if PLAN.is_file():
        return json.loads(PLAN.read_text())
    return dict(f2_lineups=0, f2_walls=200)   # pilot: F1 only


def f2_jobs(p=None):
    p = p or plan()
    ls = lineups()[:p["f2_lineups"]]
    # it240 lineups (even indices) are claimed first, then the others; walls 200+ only after all 200-wall blocks.
    order = sorted(range(len(ls)), key=lambda i: ("it240" not in ls[i], i))
    base = [("F2", f"L{i:02d}", None, s) for i in order for s in range(0, 200, BLOCK)]
    ext = [("F2", f"L{i:02d}", None, s) for i in order for s in range(200, p["f2_walls"], BLOCK)]
    return base + ext


def part(job):
    stage, a, b, start = job
    cell = f"{a}__{b}" if stage == "F1" else a
    return RESULTS / stage / "parts" / cell / f"{start:04d}.npz"
