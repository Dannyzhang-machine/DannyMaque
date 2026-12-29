"""Generate the eight multi-rule scoring sweep configs (L-3..L+3, L0, L0b) from a base config.

Usage (from train/):
    python scripts/make_scoring_configs.py configs/scoring/L0.json configs/scoring
"""
import json
import sys
from pathlib import Path

import numpy as np

base = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
SYM = (1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0)
L, W, F = (np.array(v, float) for v in ((3, 1, -1, -3), (3, -1, -1, -1), (1, 1, 1, -3)))
unit = lambda v: v / np.linalg.norm(v)


def utility(theta):
    if theta == 0:
        return list(SYM)
    t = abs(theta) / 3
    u = (1 - t) * unit(L) + t * unit(W if theta < 0 else F)
    u = u - u.mean()
    return list(u * np.linalg.norm(SYM) / np.linalg.norm(u))


lines = {f"L{t:+d}" if t else "L0": (t, 20261217, 520_000_000) for t in range(-3, 4)}
lines["L0b"] = (0, 20261218, 540_000_000)
for name, (theta, seed, seed_base) in lines.items():
    c = json.loads(json.dumps(base))
    c["models"]["policy_init"] = c["models"]["reference"] = "../models/policy/pi0_bc_20261016.pt"
    c["ppo"]["kl_coef"] = 0.0
    c["branch"]["enabled"] = True
    c["utility"] = utility(theta)
    c["seed"] = c["branch"]["seed"] = seed
    c["rollout"]["seed_base"] = seed_base
    c["schedule"]["snapshot_every"] = 10
    c["schedule"]["iterations"] = 200
    c["rollout"].update(play_devices=[], play_threads=2, encode_threads=6)
    c["ppo"]["second_device"] = "none"
    c["critic"]["device"] = "cuda:0"
    c["critic"]["human_max_shards"] = 0
    c["branch"].update(process_device_weights=[1.0], process_rayon_threads=6, record_ranks=True)
    c["schedule"]["hang_exit_minutes"] = 90
    (out / f"{name}.json").write_text(json.dumps(c, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(name, theta, seed, seed_base, " ".join(f"{x:+.4f}" for x in c["utility"]))
