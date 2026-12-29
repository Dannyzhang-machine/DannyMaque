"""Persistent, device-isolated branch workers; same roots, seeds and outputs."""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import importlib.util
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import asdict

import numpy as np


def partition_roots(candidates, k, jobs_per_call, count, weights=None):
    """Preserve the original simulation chunk boundaries and global seed IDs."""
    per = max(1, int(jobs_per_call) // max(1, int((candidates >= 0).sum(1).mean() * k)))
    chunks = [np.arange(s, min(len(candidates), s + per)) for s in range(0, len(candidates), per)]
    if weights:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (count,) or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("device weights must be finite and positive, one per GPU")
        groups = [[] for _ in range(count)]
        work = np.zeros(count)
        for chunk in chunks:
            device = min(range(count), key=lambda i: (work[i] / weights[i], -weights[i]))
            groups[device].append(chunk)
            work[device] += int((candidates[chunk] >= 0).sum()) * k
        return per, [np.concatenate(g) if g else np.empty(0, dtype=np.int64) for g in groups]
    groups = [np.concatenate(chunks[i::count]) if chunks[i::count] else np.empty(0, dtype=np.int64)
              for i in range(count)]
    return per, groups


def _worker_main(connection, device_name, native, initial, parent_pid):
    try:
        if sys.platform.startswith("linux"):
            # Do not leave GPU services behind if the training parent is killed.
            if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
                raise RuntimeError("could not install worker parent-death cleanup")
            if os.getppid() != parent_pid:
                return
        os.environ["RAYON_NUM_THREADS"] = str(initial["cfg"].get("process_rayon_threads", 6))
        os.environ["MJ_GRAPH_MAX_BATCH"] = str(initial["cfg"].get("process_graph_max_batch", 256))
        os.environ["MJ_SP_CACHE_ENTRIES"] = initial["sp_cache_entries"]
        os.environ["MJ_POLICY_FP32_GUARD_MARGIN"] = str(initial["cfg"].get("fp32_guard_margin", os.environ.get("MJ_POLICY_FP32_GUARD_MARGIN", "0")))
        existing = sys.modules.get("libriichi")
        if existing is None:
            spec = importlib.util.spec_from_file_location("libriichi", native)
            existing = importlib.util.module_from_spec(spec)
            sys.modules["libriichi"] = existing
            spec.loader.exec_module(existing)
        elif hashlib.sha256(Path(existing.__file__).read_bytes()).digest() != hashlib.sha256(Path(native).read_bytes()).digest():
            raise RuntimeError("branch worker loaded a different native extension")
        import torch
        from . import engines
        from .branch import Brancher
        from .league import League
        profile = None
        if os.environ.get("MJ_PROFILE_INFERENCE") == "1":
            from . import inference_profile as profile
            profile.install()
        torch.set_num_threads(1)
        device = torch.device(device_name)
        torch.cuda.set_device(device)
        limit = int(initial["cfg"].get("process_graph_max_batch", 256))
        if limit not in (8, 16, 32, 64, 128, 256, 512, 1024):
            raise ValueError("invalid process_graph_max_batch")
        # Spawn imports the main module first; configure before creating engines.
        engines.BUCKETS = tuple(n for n in (8, 16, 32, 64, 128, 256, 512, 1024) if n <= limit)
        torch.backends.cuda.matmul.allow_tf32 = initial["tf32_matmul"]
        torch.backends.cudnn.allow_tf32 = initial["tf32_cudnn"]
        torch.backends.cudnn.benchmark = initial["cudnn_benchmark"]
        torch.backends.cudnn.deterministic = initial["cudnn_deterministic"]
        model = brancher = league = None
        while True:
            request = connection.recv()
            if request["command"] == "close":
                break
            if os.environ.get("MJ_COLD_SP_REUSE") == "1":
                getattr(existing.arena.KyokuSim, "sp_reuse_clear", lambda: None)()
                getattr(existing.arena.KyokuSim, "shanten_cache_clear", lambda: None)()
                getattr(existing.arena.KyokuSim, "hand_cache_clear", lambda: None)()
            started, cpu = time.monotonic(), time.process_time()
            if profile is not None:
                profile.reset()
            getattr(existing.arena.KyokuSim, "encoding_profile_reset", lambda: None)()
            checkpoint = torch.load(request["weights"], map_location="cpu", weights_only=False)
            if model is None:
                from mjpolicy.model import PolicyConfig, PolicyModel
                with engines.cuda_work(device):
                    model = PolicyModel(PolicyConfig(**checkpoint["config"])).to(device).eval()
                    model.load_state_dict(checkpoint["model"])
                league = League.from_config(initial["league"], Path("."))
                cfg = dict(initial["cfg"], process_per_device=False)
                brancher = Brancher(cfg, initial["grp"], {device: model}, league, initial["utility"])
            else:
                if model.cfg.to_dict() != checkpoint["config"]:
                    raise RuntimeError("worker policy architecture changed")
                with engines.cuda_work(device):
                    model.load_state_dict(checkpoint["model"])
            del checkpoint
            league.load_state(request["league_state"])
            brancher.cfg["_positions_per_call"] = request["positions_per_call"]
            batch = {k: torch.from_numpy(v) for k, v in request["batch"].items()}
            result = brancher.run(request["logs"], request["specs"], batch, request["selected"],
                                  request["iteration"], max_seconds=request["max_seconds"])
            result["worker"] = dict(pid=os.getpid(), device=device_name, seconds=time.monotonic() - started,
                                    jobs=result["jobs"], done=result["done"],
                                    cpu_seconds=time.process_time() - cpu,
                                    peak_reserved=torch.cuda.max_memory_reserved(device),
                                    allocated=torch.cuda.memory_allocated(device),
                                    reserved=torch.cuda.memory_reserved(device),
                                    cached_opponents=sum(len(pool) for pool in league._cache.values()),
                                    sp_cache=getattr(existing.arena.KyokuSim, "sp_cache_stats", lambda: None)(),
                                    sp_reuse=getattr(existing.arena.KyokuSim, "sp_reuse_stats", lambda: None)(),
                                    shanten_cache=getattr(existing.arena.KyokuSim, "shanten_cache_stats", lambda: None)(),
                                    hand_cache=getattr(existing.arena.KyokuSim, "hand_cache_stats", lambda: None)(),
                                    encoding_profile=getattr(existing.arena.KyokuSim, "encoding_profile", lambda: None)(),
                                    inference_profile=profile.stats() if profile is not None else None,
                                    fp32_guard=engines.fp32_guard_stats())
            connection.send({"result": result})
            del result, request, batch
    except EOFError:
        pass
    except BaseException:
        error = traceback.format_exc()
        try:
            connection.send({"error": error})
        except (BrokenPipeError, EOFError, OSError):
            pass
        print(error, file=sys.stderr, flush=True)
    finally:
        connection.close()


class ProcessBrancher:
    def __init__(self, cfg, grp_path, learners, league, utility):
        import torch
        import torch.multiprocessing as mp
        from . import load_libriichi
        if not learners or any(d.type != "cuda" for d in learners):
            raise ValueError("process branches require CUDA devices")
        if int(cfg.get("process_rayon_threads", 6)) < 1:
            raise ValueError("process_rayon_threads must be positive")
        self.cfg, self.learners, self.league = cfg, learners, league
        self._directory = tempfile.TemporaryDirectory(prefix="mjbranch-")
        self._weights = Path(self._directory.name) / "policy.pt"
        self._children = []
        self._closed = False
        self._run_lock = threading.Lock()
        initial = dict(cfg=dict(cfg), grp=str(grp_path), league=asdict(league), utility=list(utility),
                       sp_cache_entries=os.environ.get("MJ_SP_CACHE_ENTRIES", "0"),
                       tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                       tf32_cudnn=torch.backends.cudnn.allow_tf32,
                       cudnn_benchmark=torch.backends.cudnn.benchmark,
                       cudnn_deterministic=torch.backends.cudnn.deterministic)
        context = mp.get_context("spawn")
        try:
            for device in learners:
                parent, child = context.Pipe()
                process = context.Process(target=_worker_main,
                    args=(child, str(device), str(load_libriichi().__file__), initial, os.getpid()), daemon=True)
                process.start()
                child.close()
                self._children.append((process, parent))
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def run(self, logs, log_specs, batch, selected, iteration, max_seconds=None):
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("a branch request is already running")
        try:
            return self._run(logs, log_specs, batch, selected, iteration, max_seconds)
        finally:
            self._run_lock.release()

    def _run(self, logs, log_specs, batch, selected, iteration, max_seconds=None):
        import torch
        from multiprocessing.connection import wait
        if self._closed:
            raise RuntimeError("branch workers are closed")
        started = time.monotonic()
        rows, candidates = selected["rows"], selected["cand"]
        count, columns = candidates.shape
        k = int(self.cfg["k"])
        result = dict(u=np.full((count, columns, k), np.nan, dtype=np.float32), jobs=0, errors=0,
                      error_examples=[], seconds=0.0, done=0, workers=[])
        if self.cfg.get("record_ranks"):
            result["ranks"] = np.full((count, columns, k, 4), np.nan, dtype=np.float32)
            result["steps"] = np.full((count, columns, k), -1, dtype=np.int32)
        if not count:
            return result
        per, groups = partition_roots(candidates, k, self.cfg["jobs_per_call"], len(self._children),
                                      self.cfg.get("process_device_weights") if len(self._children) > 1 else None)
        root_ids = np.asarray(selected.get("root_ids", np.arange(count)))
        model = next(iter(self.learners.values()))
        weights = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
        temp = self._weights.with_suffix(".tmp")
        torch.save(dict(model=weights, config=model.cfg.to_dict(), kind="policy_rl"), temp)
        temp.replace(self._weights)
        del weights
        limit = float(self.cfg["max_seconds"] if max_seconds is None else max_seconds)
        pending = []
        try:
            for (process, connection), indices in zip(self._children, groups):
                if not len(indices):
                    continue
                mini = {key: batch[key][rows[indices]].detach().cpu().numpy()
                        for key in ("game_ref", "seat", "kyoku", "event_idx")}
                connection.send(dict(command="run", weights=str(self._weights), batch=mini,
                    selected=dict(rows=np.arange(len(indices)), cand=candidates[indices], root_ids=root_ids[indices]),
                    logs=logs, specs=log_specs, iteration=iteration, max_seconds=limit,
                    positions_per_call=per, league_state=self.league.state()))
                pending.append((process, connection, indices))
            waiting = {connection: (process, indices) for process, connection, indices in pending}
            while waiting:
                remaining = max(0.0, limit + 180 - (time.monotonic() - started))
                ready = wait([*waiting, *(p.sentinel for p, _ in waiting.values())], remaining)
                if not ready:
                    raise TimeoutError(f"branch workers exceeded {limit + 180:.0f}s")
                for connection in list(waiting):
                    process, indices = waiting[connection]
                    if connection not in ready:
                        continue
                    response = connection.recv()
                    if "error" in response:
                        raise RuntimeError(response["error"])
                    part = response["result"]
                    result["u"][indices] = part["u"]
                    if "ranks" in result:
                        result["ranks"][indices] = part["ranks"]
                    if "steps" in result and "steps" in part:
                        result["steps"][indices] = part["steps"]
                    for key in ("jobs", "errors", "done"):
                        result[key] += part[key]
                    result["error_examples"].extend(part["error_examples"][:5])
                    result["workers"].append(part["worker"])
                    del waiting[connection]
                for process, _ in waiting.values():
                    if process.sentinel in ready:
                        raise RuntimeError(f"branch worker {process.pid} exited with {process.exitcode}")
        except BaseException:
            self.close()
            raise
        result["error_examples"] = result["error_examples"][:5]
        result["seconds"] = time.monotonic() - started
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        for process, connection in self._children:
            try:
                connection.send({"command": "close"})
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process, connection in self._children:
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            connection.close()
        self._directory.cleanup()
        self._children.clear()
        self.learners = {}
        atexit.unregister(self.close)
