"""一个评估单元里每局的座位安排。

每个种子打 4 局，挑战者轮流坐 0..3 号座位（复式）。第 r 局挑战者坐 r 号，其余三席按 (r+1, r+2, r+3) 的顺序坐对手 o1, o2, o3：
- 1v3：三席都是同一个对手；
- 混合桌：每个种子从对手池里按种子确定地抽三个（池子不少于 3 个时互不相同），四局里三个对手的相对顺序不变。
所有挑战者打同样的种子和同样的对手安排，所以挑战者之间可以逐局配对。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .config import EvalConfig, Unit, unit_seeds


@dataclass(frozen=True)
class GameSpec:
    challenger: str
    seed: int
    rotation: int  # 挑战者的座位
    seats: tuple[str, str, str, str]  # 每个座位的引擎名

    def log_name(self, fmt: str) -> str:
        return f"{fmt}_{self.seed}_{self.rotation}_{self.challenger}.json.gz"


def mixed_opponents(pool: list[str], seed: int) -> list[str]:
    rng = random.Random(seed * 2654435761 % (1 << 61))
    return rng.sample(pool, 3) if len(pool) >= 3 else [rng.choice(pool) for _ in range(3)]


def unit_games(cfg: EvalConfig, unit: Unit, challengers: list[str]) -> list[GameSpec]:
    f = cfg.format(unit.fmt)
    games = []
    for c in challengers:
        for seed in unit_seeds(cfg, unit):
            opps = [f.opponent] * 3 if f.kind == "1v3" else mixed_opponents(f.pool, seed)
            for r in range(4):
                seats = [""] * 4
                seats[r] = c
                for j in range(3):
                    seats[(r + 1 + j) % 4] = opps[j]
                games.append(GameSpec(c, seed, r, tuple(seats)))
    return games
