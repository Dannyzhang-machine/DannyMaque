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

import numpy as np

from . import load_libriichi

SPLITS = "abcd"


@dataclass
class GameLog:
    path: Path
    learner_seats: list[int]
    opponent: str
    seed: int
    seat_specs: list | None = None
    seat_weights: np.ndarray | None = None  # [4, 5] float32 normalized settlement weights, or None (legacy)
    table_kind: str | None = None  # "hetero" | "homo" | "anchor" | None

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


def play_tables(
    learner,
    items: list[tuple],
    *,
    key: int,
    log_dir: Path,
    league=None,
    device=None,
    slot: int = 0,
    seed_offset: int = 0,
) -> tuple[list[GameLog], list[tuple[list[int], list[int]]]]:
    """Run a batch of arbitrary 4-seat tables via `libriichi.arena.Table`.

    Args:
        learner: PolicyEngine for the current learner (supports `.with_settlement(w)` when settlement_dim > 0).
        items: list of `(roster, seed)` where `roster` is a `settlement.TableRoster`.
        key: wall shuffle key.
        log_dir: directory to write gzipped MJAI logs.
        league: optional League instance used to resolve external anchor / snapshot engines.
        device: torch.device for league engines (defaults to `learner.device`).
        slot: rollout worker slot index for per-slot engine caching.
        seed_offset: deterministic offset mixed into engine RNG seeds.

    Returns:
        (logs, outcomes) where `logs` is a list of `GameLog` with `seat_specs`, `seat_weights`, `table_kind`
        populated, and `outcomes` is the raw `[(final_scores[4], ranks[4]), ...]` from `Table.play`.
    """
    from .league import OpponentSpec  # noqa: PLC0415

    if not items:
        return [], []
    lib = load_libriichi()
    if not hasattr(lib.arena, "Table"):
        raise ImportError("libriichi 没有 arena.Table：需要仓库里的补丁版（bash scripts/build_libriichi.sh）")
    log_dir = Path(log_dir)
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True)

    dev = learner.device if device is None else device
    engines: list = []
    eng_index: dict[tuple[str, bytes], int] = {}
    self_spec = OpponentSpec("self", "self", "")

    def get_engine_idx(role: str, w_vec: np.ndarray) -> tuple[int, OpponentSpec]:
        w_arr = np.asarray(w_vec, dtype=np.float32).reshape(-1)
        if role == "learner":
            spec = self_spec
            ekey = ("learner", w_arr.tobytes() if getattr(learner, "w_dim", 0) > 0 else b"")
            if ekey not in eng_index:
                eng = learner.with_settlement(w_arr, name="learner") if hasattr(learner, "with_settlement") else learner
                eng.seed(seed_offset * 7919 + len(engines) * 104729 + key)
                eng_index[ekey] = len(engines)
                engines.append(eng)
            return eng_index[ekey], spec
        if role.startswith("snapshot:"):
            if league is None:
                raise ValueError("Snapshot seat requires `league`")
            path = role[len("snapshot:"):]
            spec = league.snapshot_spec(path)
            base_eng = league.engine(spec, dev, slot=slot)
            ekey = (role, w_arr.tobytes() if getattr(base_eng, "w_dim", 0) > 0 else b"")
            if ekey not in eng_index:
                eng = (base_eng.with_settlement(w_arr, name=spec.name)
                       if hasattr(base_eng, "with_settlement") else base_eng)
                eng.seed(seed_offset * 13001 + len(engines) * 104729 + key)
                eng_index[ekey] = len(engines)
                engines.append(eng)
            return eng_index[ekey], spec
        if role.startswith("anchor:"):
            if league is None:
                raise ValueError("Anchor seat requires `league`")
            name = role[len("anchor:"):]
            spec = league.spec_by_name(name)
            ekey = (role, b"")
            if ekey not in eng_index:
                eng = league.engine(spec, dev, slot=slot)
                eng.seed(seed_offset * 21001 + len(engines) * 104729 + key)
                eng_index[ekey] = len(engines)
                engines.append(eng)
            return eng_index[ekey], spec
        raise ValueError(f"Unknown seat role: {role!r}")

    seats_arg: list[list[int]] = []
    seeds_arg: list[tuple[int, int]] = []
    log_names: list[str] = []
    per_game_specs: list[list[OpponentSpec]] = []

    for idx, (roster, seed) in enumerate(items):
        eidx = []
        gspecs = []
        for s in range(4):
            ei, sp = get_engine_idx(roster.seat_roles[s], roster.seat_weights[s])
            eidx.append(ei)
            gspecs.append(sp)
        seats_arg.append(eidx)
        seeds_arg.append((int(seed), int(key)))
        log_names.append(f"{int(seed)}_{int(key)}_{idx:04d}.json.gz")
        per_game_specs.append(gspecs)

    table = lib.arena.Table(disable_progress_bar=True, log_dir=str(log_dir))
    outcomes = table.play(engines, seats_arg, seeds_arg, log_names)

    logs: list[GameLog] = []
    for idx, ((roster, seed), fname, gspecs) in enumerate(zip(items, log_names, per_game_specs)):
        path = log_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"libriichi 没有写出牌谱 {path}")
        opp_label = roster.anchor_name if roster.kind == "anchor" and roster.anchor_name else f"self_{roster.kind}"
        logs.append(
            GameLog(
                path=path,
                learner_seats=list(roster.learner_seats),
                opponent=opp_label,
                seed=int(seed),
                seat_specs=gspecs,
                seat_weights=np.asarray(roster.seat_weights, dtype=np.float32).copy(),
                table_kind=roster.kind,
            )
        )
    return logs, [(list(sc), list(rk)) for sc, rk in outcomes]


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
