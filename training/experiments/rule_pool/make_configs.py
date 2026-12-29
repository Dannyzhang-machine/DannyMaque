"""写六份配置：python make_configs.py。底子是 5% 阈值版的 L0 配置，只改下面列出的项。"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2] / "explanation/v9_scoring/code/threshold_configs/L0.json"
V9 = "runs/init"
# 点：（中文名，名次分含顺位马，第一段的替补）
POINTS = {
    "S3": ("防守 雀圣三", (135, 65, -5, -255), f"{V9}/L+2.pt"),
    "J3": ("偏防守 雀杰三", (95, 45, -5, -135), f"{V9}/L+1.pt"),
    "AVG": ("平均", (3, 1, -1, -3), f"{V9}/it240.pt"),
    "J3R": ("偏进攻 雀杰三反转", (135, 5, -45, -95), f"{V9}/L-1.pt"),
    "S3R": ("进攻 雀圣三反转", (255, 5, -65, -135), f"{V9}/L-2.pt"),
}
START = f"{V9}/it240.pt"
SEED, WALLS = 20261224, 900_000_000


def utility(points):
    """减去平均分，再缩放到与对称顺位 (1, 1/3, -1/3, -1) 同样的长度。"""
    u = np.array(points, float)
    u -= u.mean()
    return (u * np.sqrt(20 / 9) / np.linalg.norm(u)).tolist()


def make(own, control=False):
    c = json.loads(BASE.read_text(encoding="utf-8"))
    c["models"]["policy_init"] = c["models"]["reference"] = START
    c["league"]["opponents"] = []
    c["utility"] = utility(POINTS[own][1])
    c["seed"] = c["branch"]["seed"] = SEED
    c["rollout"].update(seed_base=WALLS, seeds_per_iter=125, opponents_per_iter=1)
    c["schedule"].update(iterations=100, snapshot_every=10)
    # 批加大：每次更新 2048 → 8192 个局面，每轮局面 8192 → 16384，学习率 5e-6 → 1e-5
    c["ppo"].update(minibatch=512, accum=16, epochs=2, lr=1e-5)
    c["branch"].update(max_positions=16384, budget_jobs=327680)
    names = [own] if control else list(POINTS)
    c["pool"] = {"enabled": True, "own": own, "points": names,
                 # 自己这一点从 it240 起步，别的点第一段用 v9 替补
                 "init": {n: START if n == own else POINTS[n][2] for n in names}}
    return c


if __name__ == "__main__":
    for name in POINTS:
        for tag, control in ((name, False),) + (((name + "_self", True),) if name == "S3" else ()):
            c = make(name, control)
            (HERE / "configs" / f"{tag}.json").write_text(json.dumps(c, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
            print(f"{tag:8s}", POINTS[name][0], " ".join(f"{x:+.4f}" for x in c["utility"]))
    # 五模型合并训练（train_league）
    base = make("AVG")
    c = {"start": START, "grp": base["models"]["grp"], "points": {n: utility(v[1]) for n, v in POINTS.items()},
         "seed": SEED, "walls": 910_000_000, "encode_threads": 6, "chunks": 8, "snapshot_every": 5,
         "service": {"service": "../sp_threshold_20261223", "producers": 4, "rayon": 5, "slice_jobs": 16384},
         "branch": base["branch"],
         "ppo": {"lr": 1e-5, "epochs": 2, "minibatch": 512, "accum": 16, "clip": 0.2, "grad_clip": 1.0, "reserve_gb": 2.0}}
    (HERE / "configs" / "league.json").write_text(json.dumps(c, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
