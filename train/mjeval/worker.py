"""每张卡一个常驻进程：对局线程 + 编码线程 + 打分线程。

    任务队列（主进程发来的评估单元）
      → 对局线程 ×play_threads：libriichi.arena.Table 打完一个单元里所有挑战者的局（每个线程一套引擎实例）
      → 牌谱 → 编码线程 ×encode_threads：mjeval.luck.encode（Rust 编码，释放 GIL）
      → 打分线程：mjeval.luck.LuckScorer.score（V_g 大批量前向）
      → 一个（单元, 挑战者）的局全部打完分后写 parts/<格式>/<挑战者>/<块>.json 与 .diag.npz

CPU 与 GPU 同时忙：对局线程在 Rust 里推进牌局、编码观测（rayon），等模型时释放 GIL；编码线程吃 CPU；打分线程吃 GPU。
内存：编码好的局面按字节数限流（resources.queue_gb），对局线程在后面排队；进程 RSS 超过 max_rss_gb 时暂停对局，
持续 5 分钟仍超出则退出（主进程会报告；重跑同一命令即续跑）。
"""

from __future__ import annotations

import gzip
import json
import os
import queue
import shutil
import tempfile
import threading
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np


class ByteBudget:
    """按字节数限流的信号量：acquire 超过上限时等待（单个超过上限的条目在空闲时也放行）。"""

    def __init__(self, limit: int):
        self.limit, self.used = limit, 0
        self.cond = threading.Condition()

    def acquire(self, n: int, stop: threading.Event):
        with self.cond:
            while self.used > 0 and self.used + n > self.limit and not stop.is_set():
                self.cond.wait(1.0)
            self.used += n

    def release(self, n: int):
        with self.cond:
            self.used -= n
            self.cond.notify_all()


def rss_gb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return float("nan")


def part_path(out_dir: Path, fmt: str, challenger: str, index: int) -> Path:
    return out_dir / "parts" / fmt / challenger / f"{index:06d}.json"


def worker_main(gpu: str, cfg_kwargs: dict, out_dir: str, tasks, events, stop_flag):
    """子进程入口（spawn）。tasks：评估单元（None = 结束）；events：发回主进程的状态消息。"""
    res = None
    try:
        from .config import load  # noqa: PLC0415

        cfg = load(**cfg_kwargs)
        res = cfg.resources
        os.environ.setdefault("RAYON_NUM_THREADS", str(res["rayon_threads"]))
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        _Worker(gpu, cfg, Path(out_dir), tasks, events, stop_flag).run()
    except BaseException as e:  # noqa: BLE001
        events.put({"type": "error", "gpu": gpu, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})
        raise


class _Worker:
    def __init__(self, gpu, cfg, out_dir, tasks, events, stop_flag):
        import torch  # noqa: PLC0415

        from mjselfplay import load_libriichi  # noqa: PLC0415

        from .luck import LuckScorer  # noqa: PLC0415

        self.cfg, self.out_dir, self.tasks, self.events, self.stop_flag = cfg, out_dir, tasks, events, stop_flag
        self.gpu = gpu
        self.device = torch.device(f"cuda:{gpu}" if gpu != "cpu" and torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.lib = load_libriichi()
        if not hasattr(self.lib.arena, "Table"):
            raise ImportError(
                "libriichi 没有 arena.Table：请先在仓库根目录运行 python scripts/setup_engine.py，"
                "再在 train 目录运行 bash scripts/build_libriichi.sh"
            )
        res = cfg.resources
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.text_q: queue.Queue = queue.Queue(maxsize=256)
        self.score_q: queue.Queue = queue.Queue()
        self.budget = ByteBudget(int(float(res.get("queue_gb", 6.0)) * (1 << 30)))
        self.scorer = LuckScorer(cfg.luck, cfg.utility, self.device, amp=res["amp"]) if cfg.luck["enabled"] else None
        self.lock = threading.Lock()
        self.pending: dict[tuple, dict] = {}  # (单元, 挑战者) → {expected, records, diags}
        self.errors: list[BaseException] = []
        self.log_root = Path(tempfile.mkdtemp(prefix="mjeval_", dir=out_dir))

    # ---- 线程 ----
    def run(self):
        res = self.cfg.resources
        threads = [threading.Thread(target=self._guard(self._play), args=(i,), name=f"play{i}", daemon=True)
                   for i in range(int(res["play_threads"]))]
        threads += [threading.Thread(target=self._guard(self._encode), name=f"enc{i}", daemon=True)
                    for i in range(int(res["encode_threads"]))]
        scorer = threading.Thread(target=self._guard(self._score), name="score", daemon=True)
        mem = threading.Thread(target=self._guard(self._memory), name="mem", daemon=True)
        for t in [*threads, scorer, mem]:
            t.start()
        self.events.put({"type": "ready", "gpu": self.gpu, "device": str(self.device)})
        n_play = int(res["play_threads"])
        for t in threads[:n_play]:
            t.join()
        for _ in range(int(res["encode_threads"])):
            self.text_q.put(None)
        for t in threads[n_play:]:
            t.join()
        self.score_q.put(None)
        scorer.join()
        self.stop.set()
        shutil.rmtree(self.log_root, ignore_errors=True)
        if self.errors:
            raise self.errors[0]
        self.events.put({"type": "done", "gpu": self.gpu})

    def _guard(self, fn):
        def wrapped(*a):
            try:
                fn(*a)
            except BaseException as e:  # noqa: BLE001
                self.errors.append(e)
                self.events.put({"type": "error", "gpu": self.gpu, "error": f"{type(e).__name__}: {e}",
                                 "trace": traceback.format_exc()})
                self.stop.set()
        return wrapped

    def _memory(self):
        limit = float(self.cfg.resources["max_rss_gb"])
        over_since = None
        while not self.stop.is_set():
            r = rss_gb()
            if r > limit:
                self.pause.set()
                over_since = over_since or time.time()
                if time.time() - over_since > 300:
                    raise MemoryError(f"进程内存 {r:.1f} GB 持续 5 分钟超过上限 {limit} GB")
            else:
                self.pause.clear()
                over_since = None
            self.events.put({"type": "mem", "gpu": self.gpu, "rss_gb": r, "queue_gb": self.budget.used / (1 << 30)})
            self.stop.wait(15.0)

    def _engines(self, names: list[str]) -> dict:
        from mjselfplay.evaluate import make_engine  # noqa: PLC0415

        specs = self.cfg.challengers | self.cfg.opponents
        return {n: make_engine(specs[n], self.device, n, temperature=0.0) for n in names}

    def _play(self, slot: int):
        from .tables import unit_games  # noqa: PLC0415

        cache: dict = {}
        key = self._eval_key()
        while not self.stop.is_set():
            try:
                unit = self.tasks.get(timeout=1.0)
            except queue.Empty:
                if self.stop_flag.is_set():
                    return
                continue
            if unit is None:
                return
            while self.pause.is_set() and not self.stop.is_set():
                time.sleep(1.0)
            fmt = self.cfg.format(unit.fmt)
            todo = [c for c in self.cfg.challengers if not part_path(self.out_dir, unit.fmt, c, unit.index).exists()]
            if not todo:
                self.events.put({"type": "unit", "unit": unit.key, "skipped": True})
                continue
            games = unit_games(self.cfg, unit, todo)
            needed = sorted({n for g in games for n in g.seats})
            for n in needed:
                if n not in cache:
                    cache |= self._engines([n])
            names = list(needed)
            idx = {n: i for i, n in enumerate(names)}
            log_dir = self.log_root / f"{slot}_{unit.fmt}_{unit.index}"
            log_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            table = self.lib.arena.Table(disable_progress_bar=True, log_dir=str(log_dir))
            out = table.play([cache[n] for n in names], [[idx[s] for s in g.seats] for g in games],
                             [(g.seed, key) for g in games], [g.log_name(unit.fmt) for g in games])
            play_sec = time.time() - t0
            with self.lock:
                for c in todo:
                    self.pending[(unit.key, c)] = {"expected": sum(g.challenger == c for g in games), "records": [],
                                                    "diags": [], "unit": unit, "play_sec": play_sec,
                                                    "t0": time.time(), "opponents": fmt.opponents()}
            keep = self.out_dir / "logs" / unit.fmt if self.cfg.resources["keep_logs"] else None
            for i, (g, (scores, ranks)) in enumerate(zip(games, out)):
                path = log_dir / g.log_name(unit.fmt)
                with gzip.open(path, "rt", encoding="utf-8") as f:
                    text = f.read()
                if keep is not None:
                    keep.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(path), keep / path.name)
                meta = {"unit": unit.key, "fmt": unit.fmt, "block": unit.index, "challenger": g.challenger,
                        "game_seed": g.seed, "rotation": g.rotation, "seats": list(g.seats),
                        "scores": list(scores), "ranks": list(ranks)}
                self.text_q.put((text, meta, g.rotation, (g.seed * 4 + g.rotation) * 2654435761 % (1 << 63)))
            shutil.rmtree(log_dir, ignore_errors=True)
            self.events.put({"type": "played", "unit": unit.key, "games": len(games), "sec": play_sec})

    def _eval_key(self) -> int:
        from .config import EVAL_KEY  # noqa: PLC0415

        return EVAL_KEY

    def _encode(self):
        from .luck import EncodedGame, encode, encoded_bytes  # noqa: PLC0415

        luck_cfg = self.cfg.luck
        while True:
            item = self.text_q.get()
            if item is None:
                return
            text, meta, seat, seed = item
            if self.scorer is None:
                from mjgrp.extract import extract_text  # noqa: PLC0415

                rec = extract_text(text)
                g = EncodedGame(meta, seat, int(rec.rank_by_player[seat]), int(rec.final_scores[seat]),
                                np.asarray(rec.boundaries), None)
                self._finish(g, None)
                continue
            t0 = time.time()
            g = encode(text, meta, seat, luck_cfg, seed)
            g.meta = {**g.meta, "encode_sec": time.time() - t0}
            n = encoded_bytes(g)
            self.budget.acquire(n, self.stop)
            self.score_q.put((g, n))

    def _score(self):
        while True:
            item = self.score_q.get()
            if item is None:
                return
            g, n = item
            t0 = time.time()
            try:
                r = self.scorer.score(g)
            finally:
                self.budget.release(n)
            r["record"]["score_sec"] = time.time() - t0
            self._finish_scored(r)

    def _finish(self, g, _):
        u = float(self.cfg.utility[g.rank])
        self._finish_scored({"record": {**g.meta, "seat": g.seat, "rank": g.rank, "score": g.final_score, "u": u},
                             "diag": None})

    def _finish_scored(self, r: dict):
        rec = r["record"]
        k = (rec["unit"], rec["challenger"])
        with self.lock:
            p = self.pending[k]
            p["records"].append(rec)
            if r["diag"] is not None:
                d = dict(r["diag"])
                d["game"] = np.full(len(d["u_vg"]), len(p["records"]) - 1, dtype=np.int32)
                p["diags"].append(d)
            done = len(p["records"]) == p["expected"]
            if done:
                del self.pending[k]
        if done:
            self._write(p, rec["challenger"])

    def _write(self, p: dict, challenger: str):
        unit = p["unit"]
        path = part_path(self.out_dir, unit.fmt, challenger, unit.index)
        path.parent.mkdir(parents=True, exist_ok=True)
        records = sorted(p["records"], key=lambda r: (r["game_seed"], r["rotation"]))
        if p["diags"]:
            # game 列按排序后的局号重编
            order = {id(r): i for i, r in enumerate(records)}
            remap = np.array([order[id(r)] for r in p["records"]], dtype=np.int32)
            diag = {k: np.concatenate([d[k] for d in p["diags"]]) for k in p["diags"][0]}
            diag["game"] = remap[diag["game"]]
            tmp = path.with_suffix(".diag.tmp.npz")
            np.savez_compressed(tmp, **diag)
            tmp.replace(path.with_suffix(".diag.npz"))
        body = {"unit": unit.key, "fmt": unit.fmt, "block": unit.index, "challenger": challenger,
                "opponents": p["opponents"], "play_sec": p["play_sec"], "records": records}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)  # 写完再改名：中断时不会留下半个结果
        self.events.put({"type": "part", "unit": unit.key, "challenger": challenger, "games": len(records),
                         "sec": time.time() - p["t0"]})


def scan_parts(out_dir: Path) -> dict:
    """{(格式, 挑战者): {块: 记录列表}}"""
    out: dict = defaultdict(dict)
    root = out_dir / "parts"
    if not root.exists():
        return out
    for p in root.glob("*/*/*.json"):
        body = json.loads(p.read_text(encoding="utf-8"))
        out[(body["fmt"], body["challenger"])][int(body["block"])] = body["records"]
    return out
