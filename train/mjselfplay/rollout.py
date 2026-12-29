"""libriichi 对战 → 牌谱清单。

`libriichi.arena.OneVsThree.py_vs_py(challenger, champion, seed_start=(种子, key), seed_count)`：
每个种子用同一副牌山打 4 局，挑战者依次坐 0/1/2/3 号座位、其余三席是对手（duplicate 1v3），
牌谱写成 `{种子}_{key}_{a|b|c|d}.json.gz`，a..d 即挑战者座位 0..3。规则为天凤半庄。
对手就是学习者本身时（纯自对弈），四个座位都是学习者；默认每局只取一个座位进训练批（self_play_seats）。

几场对局可以在几个线程里同时跑（run_slots）：libriichi 的对局循环在 Rust 里、释放 GIL，
只在调用模型时拿一下 GIL，所以多开几个对局（各自一套引擎实例）就能用满更多的核。
"""

from __future__ import annotations

import gzip
import queue
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from . import load_libriichi

SPLITS = "abcd"


@dataclass
class GameLog:
    path: Path
    learner_seats: list[int]
    opponent: str
    seed: int

    def text(self) -> str:
        with gzip.open(self.path, "rt", encoding="utf-8") as f:
            return f.read()


def play(learner, opponent, *, seed_start: int, seed_count: int, key: int, log_dir: Path,
         self_play: bool = False, self_play_seats: int = 4) -> tuple[list[GameLog], list[int]]:
    """跑 seed_count 个种子（4×seed_count 局）。返回 (牌谱清单, 学习者各名次次数 [4])。

    self_play_seats：纯自对弈时每局取几个座位进训练批。第 i 局（a..d）取座位 i, i+1, …，
    取 1 个时与 duplicate 的挑战者座位相同，每副牌山四个座位各取一次。
    """
    if not 1 <= self_play_seats <= 4:
        raise ValueError(f"self_play_seats 应在 1..4（是 {self_play_seats}）")
    lib = load_libriichi()
    log_dir = Path(log_dir)
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True)
    learner.seed(seed_start * 7919 + key)
    if not self_play:
        opponent.seed(seed_start * 104729 + key)
    env = lib.arena.OneVsThree(disable_progress_bar=True, log_dir=str(log_dir))
    # Shared fixed opponents may have been used by branch-only simulations.
    # Real games still need the complete metadata contract.
    learner.branch_actions_only = False
    if opponent is not None:
        opponent.branch_actions_only = False
    rankings = env.py_vs_py(challenger=learner, champion=learner if self_play else opponent,
                            seed_start=(seed_start, key), seed_count=seed_count)
    logs = []
    for seed in range(seed_start, seed_start + seed_count):
        for i, split in enumerate(SPLITS):
            path = log_dir / f"{seed}_{key}_{split}.json.gz"
            if not path.exists():
                raise FileNotFoundError(f"libriichi 没有写出牌谱 {path}")
            seats = [(i + k) % 4 for k in range(self_play_seats)] if self_play else [i]
            logs.append(GameLog(path, seats, "self" if self_play else opponent.name, seed))
    return logs, list(rankings)


def split_seeds(seed_start: int, seed_count: int, parts: int) -> list[tuple[int, int]]:
    """[seed_start, seed_start + seed_count) 切成 parts 段连续的种子 → [(起点, 个数)]，空段丢掉。"""
    parts = max(1, min(parts, seed_count))
    base, extra = divmod(seed_count, parts)
    out, s = [], seed_start
    for j in range(parts):
        k = base + (j < extra)
        if k:
            out.append((s, k))
        s += k
    return out


def run_slots(tasks: list, n_slots: int, fn) -> list:
    """n_slots 个线程并行跑 fn(task, slot)，结果按 tasks 的顺序返回。

    slot 固定属于一个线程，调用方按 slot 准备各自的引擎实例（同一个实例不能被两个线程同时用）。
    某个任务出错时其余线程跑完手上的任务就停，然后抛出第一个错误。
    """
    if n_slots <= 1 or len(tasks) <= 1:
        return [fn(t, 0) for t in tasks]
    todo: queue.SimpleQueue = queue.SimpleQueue()
    for item in enumerate(tasks):
        todo.put(item)
    results, errors = [None] * len(tasks), []

    def worker(slot: int):
        while not errors:
            try:
                i, task = todo.get_nowait()
            except queue.Empty:
                return
            try:
                results[i] = fn(task, slot)
            except BaseException as e:  # noqa: BLE001  交给主线程抛出
                errors.append(e)
                return

    threads = [threading.Thread(target=worker, args=(s,), name=f"play{s}", daemon=True)
               for s in range(min(n_slots, len(tasks)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results
