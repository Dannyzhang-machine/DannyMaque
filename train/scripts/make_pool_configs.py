"""Generate multi-rule pool configs (`configs/pool/*.json` and `configs/league.json`).

Usage (from train/):
    python scripts/make_pool_configs.py
"""
import json
from pathlib import Path

import numpy as np

TRAIN_DIR = Path(__file__).resolve().parents[1]
BASE = TRAIN_DIR / "configs" / "scoring" / "L0.json"
INIT_DIR = "runs/init"
START = "../models/policy/rl_it240_20261124.pt"
# Point: (label, rank payoffs incl. uma, optional stage-1 init surrogate for single-line pool)
POINTS = {
    "S3": ("avoid-4th (Saint-3)", (135, 65, -5, -255), f"{INIT_DIR}/L+2.pt"),
    "J3": ("defensive (Expert-3)", (95, 45, -5, -135), f"{INIT_DIR}/L+1.pt"),
    "AVG": ("symmetric linear", (3, 1, -1, -3), START),
    "J3R": ("offensive (J3-reversed)", (135, 5, -45, -95), f"{INIT_DIR}/L-1.pt"),
    "S3R": ("chase-1st (S3-reversed)", (255, 5, -65, -135), f"{INIT_DIR}/L-2.pt"),
}
SEED, WALLS = 20261224, 900_000_000


def utility(points):
    """Zero-mean and rescale to the L2 norm of symmetric (1, 1/3, -1/3, -1)."""
    u = np.array(points, float)
    u -= u.mean()
    return (u * np.sqrt(20 / 9) / np.linalg.norm(u)).tolist()


def make(own, control=False):
    c = json.loads(BASE.read_text(encoding="utf-8"))
    c["models"]["policy_init"] = c["models"]["reference"] = START
    c["league"]["opponents"] = []
    c["utility"] = utility(POINTS[own][1])
    c["seed"] = c["branch"]["seed"] = SEED
    c["rollout"].update(seed_base=WALLS, seeds_per_iter=125, opponents_per_iter=1, play_devices=[])
    c["schedule"].update(iterations=100, snapshot_every=10)
    c["ppo"].update(minibatch=512, accum=16, epochs=2, lr=1e-5)
    c["branch"].update(max_positions=16384, budget_jobs=327680)
    names = [own] if control else list(POINTS)
    c["pool"] = {
        "enabled": True,
        "own": own,
        "points": names,
        "init": {n: START if n == own else POINTS[n][2] for n in names},
    }
    return c


if __name__ == "__main__":
    pool_dir = TRAIN_DIR / "configs" / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    for name in POINTS:
        for tag, control in ((name, False),) + (((name + "_self", True),) if name == "S3" else ()):
            c = make(name, control)
            (pool_dir / f"{tag}.json").write_text(
                json.dumps(c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
            )
            print(f"{tag:8s}", POINTS[name][0], " ".join(f"{x:+.4f}" for x in c["utility"]))
    base = make("AVG")
    league_cfg = {
        "start": START,
        "grp": base["models"]["grp"],
        "points": {n: utility(v[1]) for n, v in POINTS.items()},
        "seed": SEED,
        "walls": 910_000_000,
        "encode_threads": 6,
        "chunks": 8,
        "snapshot_every": 5,
        "service": {"service": "../tournament/sp_batch", "producers": 4, "rayon": 5, "slice_jobs": 16384},
        "branch": base["branch"],
        "ppo": {"lr": 1e-5, "epochs": 2, "minibatch": 512, "accum": 16, "clip": 0.2, "grad_clip": 1.0, "reserve_gb": 2.0},
    }
    (TRAIN_DIR / "configs" / "league.json").write_text(
        json.dumps(league_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
