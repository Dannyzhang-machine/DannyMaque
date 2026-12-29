"""规则池：学习者一席，另外三家各自从几个计分点里等概率抽取，可以重复。

- triples：每轮把全部有序三元组各用一次（5 个点 = 125 副牌山），顺序打乱。每副牌山学习者轮坐四席，三家的相对座次不变。
- PoolPaths：第几轮该用哪份权重。自己这一点用自己最近的快照；别的点在第一段用 init 里的替补，
  之后每 sync_every 轮换成 sync/rXXX/<点>.pt。缺文件时报 MissingPool，不悄悄沿用旧权重。
- PoolPlayer：对局用的贪心引擎。换权重时原地拷贝，录好的 CUDA Graph 继续有效。
"""
from __future__ import annotations

import itertools
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import load_libriichi
from .engines import PolicyEngine, cuda_work, load_policy
from .rollout import GameLog

POOL_EXIT = 77  # 等其他线的快照
DEFAULT_POOL = {
    "enabled": False,
    "own": None,         # 本条线对应的点
    "points": [],        # 对手从这些点里抽；对照线只有自己
    "init": {},          # 点 → 第一段用的权重
    "sync": "runs/pool",
    "sync_every": 50,
    "walls": 125,        # 每轮牌山数，须是 len(points)^3 的整数倍
    "service": "../sp_threshold_20261223",  # 分叉续打用的 GPU 牌效服务
    "producers": 4,
    "rayon": 5,
    "slice_jobs": 16384,
}


class MissingPool(RuntimeError):
    pass


@dataclass
class TableLog(GameLog):
    table: tuple = ()  # 座位 0..3 → 0 = 学习者，i+1 = points[i]


def validate(cfg):
    n = len(cfg["points"])
    if not n or cfg["own"] not in cfg["points"] or len(set(cfg["points"])) != n:
        raise ValueError("pool.points 必须不重复并包含 pool.own")
    if set(cfg["init"]) != set(cfg["points"]):
        raise ValueError("pool.init 须与 pool.points 一一对应")
    if int(cfg["walls"]) <= 0 or int(cfg["walls"]) % n**3:
        raise ValueError(f"pool.walls 须是 {n**3} 的整数倍")


def triples(n_points: int, walls: int, rng) -> list[tuple[int, int, int]]:
    full = list(itertools.product(range(n_points), repeat=3))
    out = full * (walls // len(full))
    rng.shuffle(out)
    return out


def table_for(seat: int, triple) -> tuple[int, int, int, int]:
    """学习者坐 seat，三家依次坐下家、对家、上家。"""
    t = [0, 0, 0, 0]
    for k, p in enumerate(triple):
        t[(seat + 1 + k) % 4] = p + 1
    return tuple(t)


class PoolPaths:
    def __init__(self, cfg, base: Path, out: Path):
        self.cfg, self.out = cfg, Path(out)
        fix = lambda p: Path(p) if Path(p).is_absolute() else (base / p).resolve()
        self.init = {k: fix(v) for k, v in cfg["init"].items()}
        self.sync = fix(cfg["sync"])

    def at(self, iteration: int) -> list[Path]:
        """iteration 为已完成的轮数。只看不晚于它的快照，续训与一次跑完用的对手相同。"""
        stage = iteration // int(self.cfg["sync_every"]) * int(self.cfg["sync_every"])
        out = []
        for p in self.cfg["points"]:
            path = self.init[p]
            if p == self.cfg["own"]:
                own = sorted(s for s in (self.out / "snapshots").glob("it[0-9]*.pt")
                             if s.stem[2:].isdigit() and int(s.stem[2:]) <= iteration)
                path = own[-1] if own else path
            elif stage:
                path = self.sync / f"r{stage:03d}" / f"{p}.pt"
            if not path.is_file():
                raise MissingPool(str(path))
            out.append(path)
        return out


class PoolPlayer:
    def __init__(self, points, device):
        self.points, self.device = list(points), device
        self.engines, self.paths = [], []

    def refresh(self, paths):
        if not self.engines:
            self.engines = [PolicyEngine(load_policy(p, self.device), self.device, name=f"pool_{n}", temperature=0.0)
                            for n, p in zip(self.points, paths)]
        else:
            for e, old, new in zip(self.engines, self.paths, paths):
                if old != new:
                    state = torch.load(new, map_location="cpu", weights_only=False)["model"]
                    with cuda_work(self.device), torch.no_grad():
                        e.model.load_state_dict(state)
        self.paths = list(paths)


_NATIVE = threading.Lock()


def play_tables(learner, pool, walls, chosen, *, key, log_dir, points):
    """→ (TableLog 列表, 学习者名次 [局])。walls 与 chosen 等长，每副牌山 4 局。"""
    log_dir = Path(log_dir)
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True)
    learner.seed(walls[0] * 7919 + key)
    engines = [learner, *pool]
    for e in engines:
        e.branch_actions_only = False
    seats, seeds, names, logs = [], [], [], []
    for w, tri in zip(walls, chosen, strict=True):
        for r in range(4):
            t = table_for(r, tri)
            name = f"{w}_{key}_{'abcd'[r]}.json.gz"
            seats.append(list(t)); seeds.append((w, key)); names.append(name)
            logs.append(TableLog(log_dir / name, [r], "|".join(points[p] for p in tri), w, t))
    with _NATIVE:
        table = load_libriichi().arena.Table(log_dir=str(log_dir))
    res = table.play(engines, seats, seeds, names)
    if len(res) != len(logs):
        raise RuntimeError("对局数不对")
    ranks = np.array([r[1][g.learner_seats[0]] for r, g in zip(res, logs)], dtype=np.int64)
    return logs, ranks


def summarize(logs, ranks, points, utility):
    """按“桌上有这一点”分组的学习者平均顺位，以及本线自己计分下的平均值。"""
    u = np.asarray(utility)[ranks]
    out = {"utility": float(u.mean()), "rank_rate": (np.bincount(ranks, minlength=4) / len(ranks)).tolist(), "with": {}}
    seat = np.zeros(len(points), dtype=np.int64)
    tab = np.array([g.table for g in logs])
    for i, p in enumerate(points):
        m = (tab == i + 1).any(1)
        seat[i] = int((tab == i + 1).sum())
        out["with"][p] = {"games": int(m.sum()), "avg_rank": float(ranks[m].mean() + 1) if m.any() else None}
    out["opponent_seats"] = dict(zip(points, seat.tolist()))
    return out
