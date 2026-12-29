"""对手池。

每个对手一条规格：名字、类型（mortal / policy）、权重路径、抽样权重、采样温度、是否只用于评估。
纯自对弈（kind="self"）用 self_weight 控制比例。self_epsilon 为空时学习者坐全部四个座位（rl_v1 的做法）；
给定时只有一个座位是学习者，其余三席是当前权重的几乎贪心副本（ε 见 engines），和别的对手一样是 duplicate 1v3。
历史快照由训练过程加入，共享“snapshots”这一份权重，平均分给最近 keep_snapshots 个快照。
只用于评估的对手（eval_only，例如社区 582500）永远不会被抽到训练里，否则“超过它”可能只是学会了针对它。
对局引擎按需加载；shared_greedy 时固定贪心对手按 GPU 常驻共享，随机对手仍按 slot 隔离。
每个缓存池最多保留 max_cached 个引擎；共享输入输出由 cuda_work 的全局锁保护。
"""

from __future__ import annotations

import random
from bisect import bisect_right
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .engines import CUDA_GRAPH_LOCK, MortalOpponent, PolicyEngine, load_policy


@dataclass
class OpponentSpec:
    name: str
    kind: str  # mortal | policy | self
    path: str
    weight: float = 1.0
    temperature: float = 0.0
    eval_only: bool = False
    epsilon: float = 0.0  # > 0：几乎贪心，以 ε 按 softmax(logits / temperature) 抽一手

    def to_dict(self):
        return asdict(self)


@dataclass
class League:
    opponents: list[OpponentSpec]
    snapshot_weight: float = 0.5
    self_weight: float = 0.0
    keep_snapshots: int = 8
    snapshot_temperature: float = 1.0
    snapshot_epsilon: float = 0.0
    self_temperature: float = 1.0
    self_epsilon: float | None = None
    max_cached: int = 4
    stratified: bool = False
    shared_greedy: bool = False
    snapshots: list[str] = field(default_factory=list)

    def __post_init__(self):
        names = [o.name for o in self.opponents]
        if len(set(names)) != len(names):
            raise ValueError(f"对手名字重复：{names}")
        self._cache: dict[int, OrderedDict[str, object]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, cfg: dict, root: Path) -> "League":
        opponents = []
        for o in cfg["opponents"]:
            o = dict(o)
            p = Path(o["path"])
            o["path"] = str(p if p.is_absolute() else (root / p).resolve())
            opponents.append(OpponentSpec(**o))
        return cls(opponents=opponents, **{k: v for k, v in cfg.items() if k != "opponents"})

    def validate(self):
        missing = [o.path for o in self.opponents if not Path(o.path).exists()]
        if missing:
            raise FileNotFoundError("对手权重不存在：" + "、".join(missing))

    def add_snapshot(self, path: Path):
        self.snapshots.append(str(path))
        self.snapshots = self.snapshots[-self.keep_snapshots:]

    def train_pool(self) -> list[tuple[OpponentSpec, float]]:
        pool = [(o, o.weight) for o in self.opponents if not o.eval_only and o.weight > 0]
        if self.snapshots and self.snapshot_weight > 0:
            w = self.snapshot_weight / len(self.snapshots)
            pool += [(OpponentSpec(f"snapshot:{Path(s).stem}", "policy", s, temperature=self.snapshot_temperature,
                                      epsilon=self.snapshot_epsilon), w)
                     for s in self.snapshots]
        if self.self_weight > 0:
            pool.append((OpponentSpec("self", "self", "", temperature=self.self_temperature,
                                     epsilon=self.self_epsilon or 0.0), self.self_weight))
        if not pool:
            raise ValueError("训练对手池为空")
        return pool

    def sample(self, rng: random.Random, n: int) -> list[OpponentSpec]:
        pool = self.train_pool()
        if self.stratified and n > 0:
            # One draw per equal-probability interval, then randomize GPU slots.
            # With four 25% categories and n=4, every iteration covers all four.
            cumulative = []
            total = 0.0
            for _, weight in pool:
                total += weight
                cumulative.append(total)
            selected = [pool[min(bisect_right(cumulative, (i + rng.random()) * total / n),
                                 len(pool)-1)][0] for i in range(n)]
            rng.shuffle(selected)
            return selected
        return rng.choices([o for o, _ in pool], weights=[w for _, w in pool], k=n)

    def eval_opponents(self) -> list[OpponentSpec]:
        return [o for o in self.opponents if o.eval_only]

    def engine(self, spec: OpponentSpec, device: torch.device, slot: int = 0):
        """对手引擎；随机策略按 slot 隔离，启用共享时贪心策略按 GPU 复用。"""
        with self._lock:
            from .engines import cuda_work
            with cuda_work(torch.device(device)):
                return self._engine(spec, torch.device(device), slot)

    def _engine(self, spec: OpponentSpec, device: torch.device, slot: int):
        # Greedy fixed opponents have no per-game RNG state. cuda_work serializes
        # every inference, so their graph inputs/outputs can be shared as well.
        # Stochastic opponents retain per-slot engines and independent generators.
        if self.shared_greedy and spec.temperature == 0 and spec.epsilon == 0 and device.type == "cuda":
            slot = -1000 - (device.index if device.index is not None else torch.cuda.current_device())
        cache = self._cache.setdefault(slot, OrderedDict())
        key = f"{spec.path}|{spec.temperature}|{spec.epsilon}|{device}"
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        if spec.kind == "self":
            raise ValueError("纯自对弈没有独立的对手引擎，由训练循环直接用学习者")
        if spec.kind == "mortal":
            eng = MortalOpponent(Path(spec.path), device, name=spec.name, temperature=spec.temperature,
                                 epsilon=spec.epsilon)
        elif spec.kind == "policy":
            eng = PolicyEngine(load_policy(Path(spec.path), device), device, name=spec.name, temperature=spec.temperature,
                               epsilon=spec.epsilon)
        else:
            raise ValueError(f"未知对手类型 {spec.kind}")
        cache[key] = eng
        while len(cache) > self.max_cached:
            cache.popitem(last=False)
        if device.type == "cuda":
            from .engines import graph_capture_guard
            with graph_capture_guard():  # 别的线程正在录 CUDA Graph 时不能释放显存缓存
                torch.cuda.empty_cache()
        return eng

    def state(self) -> dict:
        return {"snapshots": list(self.snapshots)}

    def load_state(self, state: dict):
        self.snapshots = list(state.get("snapshots", []))
