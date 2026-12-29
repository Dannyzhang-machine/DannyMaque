"""Pluggable GPU-resident branching rollout backend for `rl_v6`.

Wraps `training/experiments/gpu_rollout/device_branch.py` behind an interface
compatible with `libriichi.arena.KyokuSim` (`prepare_prefixes`, `run_truncated`,
`run`) plus graceful `is_available(device)` detection so CPU-only or unbuilt
hosts fall back cleanly without import-time crashes.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch

_TRAINING = Path(__file__).resolve().parents[2]
_GPU_ROLLOUT_DIR = _TRAINING / "experiments" / "gpu_rollout"
_DEFAULT_NV_OUT = _GPU_ROLLOUT_DIR / "__pycache__" / "nv_encoder"

_MOD_CACHE: dict[str, Any] = {}


def _load_gpu_rollout_module(name: str):
    """Lazily load a module from `training/experiments/gpu_rollout` without polluting global sys.path."""
    if name in _MOD_CACHE:
        return _MOD_CACHE[name]
    path = _GPU_ROLLOUT_DIR / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"gpu_rollout module not found: {path}")
    if str(_GPU_ROLLOUT_DIR) not in sys.path:
        sys.path.insert(0, str(_GPU_ROLLOUT_DIR))
    spec = importlib.util.spec_from_file_location(f"_mj_gpu_rollout_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _MOD_CACHE[name] = mod
    return mod


def _detect_arch_for_device(device) -> tuple[str | None, str]:
    if not torch.cuda.is_available():
        return None, "CUDA is not available"
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return None, f"GPU branch backend requires a CUDA device, got {dev}"
    try:
        major, minor = torch.cuda.get_device_capability(dev)
    except Exception as e:  # noqa: BLE001
        return None, f"Failed to query CUDA capability for {dev}: {e}"
    return f"sm_{major}{minor}", ""


def _resolve_cubin(device=None, cubin: str | Path | None = None) -> tuple[Path | None, str]:
    arch, err = _detect_arch_for_device(device)
    if arch is None:
        return None, err
    if cubin is not None:
        p = Path(cubin)
        if p.is_file():
            return p, arch
        return None, f"Specified cubin does not exist: {p}"
    tag = arch.replace("_", "")
    tagged = _DEFAULT_NV_OUT / f"device_{tag}.cubin"
    if tagged.is_file():
        return tagged, arch
    return (
        None,
        f"GPU rollout cubin not found for {arch} (expected {tagged}). "
        f"Build it with: python training/experiments/gpu_rollout/build_device.py --arch {arch}",
    )


def _check_cuda_driver() -> tuple[bool, str]:
    try:
        if sys.platform == "win32":
            ctypes.WinDLL("nvcuda.dll")
        else:
            ctypes.CDLL("libcuda.so.1")
        return True, ""
    except OSError as e:
        return False, f"CUDA driver library unavailable: {e}"


def is_available(device=None, cubin: str | Path | None = None) -> tuple[bool, str]:
    """Check whether GPU branching backend can run on `device`.

    Never raises; always returns `(available: bool, reason: str)`.
    """
    try:
        if not (_GPU_ROLLOUT_DIR / "device_branch.py").is_file():
            return False, f"gpu_rollout sources missing under {_GPU_ROLLOUT_DIR}"
        ok_drv, drv_err = _check_cuda_driver()
        if not ok_drv:
            return False, drv_err
        cubin_file, arch_or_err = _resolve_cubin(device=device, cubin=cubin)
        if cubin_file is None:
            return False, arch_or_err
        return True, f"ready ({arch_or_err}, {cubin_file})"
    except Exception as e:  # noqa: BLE001
        return False, f"GPU branch backend probe failed: {e}"


def _slice_kyoku_prefix(lines: Sequence[str], event_idx: int) -> list[str]:
    if event_idx < 0 or event_idx >= len(lines):
        raise ValueError(f"event_idx {event_idx} out of range for {len(lines)} lines")
    start = event_idx
    while start >= 0 and '"start_kyoku"' not in lines[start]:
        start -= 1
    if start < 0:
        raise ValueError(f"start_kyoku not found before event_idx={event_idx}")
    return list(lines[start:event_idx + 1])


@dataclass
class _PrefixEntry:
    valid: bool
    seat: int
    parsed: tuple | None
    error: str | None


class GpuPrefixCache:
    """Pre-parsed kyoku prefixes reused across Sequential Halving rounds (zero JSON re-parse)."""

    def __init__(self, entries: list[_PrefixEntry]):
        self._entries = entries

    def __len__(self) -> int:
        return len(self._entries)

    def is_valid(self, prefix_id: int) -> bool:
        return 0 <= prefix_id < len(self._entries) and self._entries[prefix_id].valid

    def valid_flags(self) -> list[bool]:
        return [e.valid for e in self._entries]

    def errors(self) -> list[str | None]:
        return [e.error for e in self._entries]

    def seats(self) -> list[int]:
        return [e.seat for e in self._entries]

    @property
    def num_valid(self) -> int:
        return sum(1 for e in self._entries if e.valid)


class GpuBranchBackend:
    """Pluggable GPU rollout backend matching `libriichi.arena.KyokuSim`."""

    def __init__(
        self,
        device: str | torch.device = "cuda:0",
        *,
        cubin: str | Path | None = None,
        shuffle: str | Path | None = None,
        capacity: int | None = None,
        check_every: int = 8,
        max_steps: int = 512,
    ):
        ok, info = is_available(device=device, cubin=cubin)
        if not ok:
            raise RuntimeError(f"GpuBranchBackend unavailable: {info}")
        self.device = torch.device(device)
        cubin_file, self.arch = _resolve_cubin(device=self.device, cubin=cubin)
        self.cubin_path = cubin_file
        build_mod = _load_gpu_rollout_module("build_device")
        branch_mod = _load_gpu_rollout_module("device_branch")
        self._prefix_fn = branch_mod.prefix
        shuffle_bin = Path(shuffle) if shuffle is not None else build_mod.shuffle_path(_DEFAULT_NV_OUT)
        self.sim = branch_mod.DeviceSim(
            cubin_file,
            shuffle=shuffle_bin,
            capacity=capacity,
            device=self.device,
            check_every=check_every,
            max_steps=max_steps,
        )

    @staticmethod
    def is_available(device=None, cubin: str | Path | None = None) -> tuple[bool, str]:
        return is_available(device=device, cubin=cubin)

    @property
    def last_seconds(self) -> float | None:
        return self.sim.last_seconds

    @property
    def last_steps(self) -> int:
        return self.sim.last_steps

    @property
    def last_passes(self) -> int:
        return self.sim.last_passes

    def prepare_prefixes(
        self,
        kyoku_lines: Sequence[Sequence[str]],
        positions: Sequence[tuple[int, int, int]],
    ) -> GpuPrefixCache:
        """Parse and cache each `(kyoku_idx, event_idx, decision_seat)` once."""
        entries: list[_PrefixEntry] = []
        raw_cache: dict[tuple[int, int], tuple[tuple | None, str | None]] = {}
        for kyoku_idx, event_idx, decision_seat in positions:
            key = (int(kyoku_idx), int(event_idx))
            seat = int(decision_seat)
            if not (0 <= seat < 4):
                entries.append(_PrefixEntry(False, seat, None, f"invalid decision_seat={seat}"))
                continue
            cached = raw_cache.get(key)
            if cached is None:
                try:
                    lines = kyoku_lines[key[0]]
                    pref_lines = _slice_kyoku_prefix(lines, key[1])
                    parsed = self._prefix_fn(pref_lines)
                    cached = (parsed, None)
                except Exception as e:  # noqa: BLE001
                    cached = (None, f"prefix parse error: {e}")
                raw_cache[key] = cached
            parsed, err = cached
            entries.append(_PrefixEntry(parsed is not None, seat, parsed, err))
        return GpuPrefixCache(entries)

    def run(self, engines: Sequence[Any], jobs: Sequence[tuple], seat_weights=None):
        """Legacy full-kyoku rollout interface matching `KyokuSim.run`."""
        return self.sim.run(engines, jobs, seat_weights=seat_weights)

    def run_truncated(
        self,
        kyoku_lines=None,
        positions=None,
        jobs=None,
        engines=None,
        seat_weights=None,
        *,
        prefix_cache: GpuPrefixCache | None = None,
        batch_size: int | None = None,
        return_gpu_leaves: bool = False,
    ) -> dict[str, Any]:
        """Execute truncated / mixed H-turn rollouts on GPU.

        Supports both calling conventions:
        1. `run_truncated(kyoku_lines, positions, jobs, engines, seat_weights=None, ...)`
        2. `run_truncated(prefix_cache, jobs, engines, batch_size=..., seat_weights=None, ...)`
           (or `run_truncated(prefix_cache=cache, jobs=jobs, engines=engines, seat_weights=...)`)

        Each job tuple is `(prefix_id, forced_action, seed, eidx, max_turns)`:
        - `max_turns == 0`: full kyoku rollout.
        - `max_turns > 0`: stop when `decision_seat` reaches `at_turn() - root_turn >= max_turns`.

        Returns dict matching `KyokuSim.run_truncated`:
        `{"outcomes", "leaf_obs", "leaf_priv51", "leaf_job_idx"}`.
        """
        # Support KyokuSim positional call: run_truncated(prefix_cache, jobs, engines, [batch_size], [seat_weights])
        if isinstance(kyoku_lines, GpuPrefixCache):
            prefix_cache = kyoku_lines
            # Positional shift: (positions -> jobs, jobs -> engines, engines -> batch_size or seat_weights)
            _jobs = positions
            _engines = jobs
            _fourth = engines
            _fifth = seat_weights
            jobs = _jobs
            engines = _engines
            if isinstance(_fourth, int) and batch_size is None:
                batch_size = _fourth
                seat_weights = _fifth
            elif _fourth is not None and seat_weights is None:
                seat_weights = _fourth
        elif prefix_cache is None:
            if kyoku_lines is None or positions is None:
                raise ValueError("Provide either (kyoku_lines, positions) or prefix_cache")
            prefix_cache = self.prepare_prefixes(kyoku_lines, positions)

        if jobs is None or engines is None:
            raise ValueError("jobs and engines are required")

        n_total = len(jobs)
        if n_total == 0:
            if return_gpu_leaves:
                return {
                    "outcomes": [],
                    "leaf_obs": torch.empty((0, 1012, 34), dtype=torch.float16, device=self.device),
                    "leaf_priv51": torch.empty((0, 51, 34), dtype=torch.float16, device=self.device),
                    "leaf_job_idx": torch.empty((0,), dtype=torch.int32, device=self.device),
                }
            return {
                "outcomes": [],
                "leaf_obs": np.empty((0, 1012, 34), dtype=np.float16),
                "leaf_priv51": np.empty((0, 51, 34), dtype=np.float16),
                "leaf_job_idx": np.empty((0,), dtype=np.int32),
            }

        valid_orig_idx: list[int] = []
        device_jobs: list[tuple] = []
        outcomes: list[dict[str, Any] | None] = [None] * n_total
        entries = prefix_cache._entries

        for j_idx, job in enumerate(jobs):
            prefix_id, forced_action, seed, eidx, max_turns = job
            pid = int(prefix_id)
            if not (0 <= pid < len(entries)) or not entries[pid].valid:
                err_msg = (
                    entries[pid].error
                    if 0 <= pid < len(entries)
                    else f"prefix_id {pid} out of range (0..{len(entries)})"
                )
                outcomes[j_idx] = {
                    "ok": False,
                    "truncated": False,
                    "leaf_idx": -1,
                    "turns": 0,
                    "scores": [0, 0, 0, 0],
                    "kyoku_end": None,
                    "kyotaku_left": 0,
                    "has_hora": False,
                    "can_renchan": False,
                    "has_abortive_ryukyoku": False,
                    "free_decisions": 0,
                    "error": err_msg,
                }
                continue
            ent = entries[pid]
            valid_orig_idx.append(j_idx)
            device_jobs.append((ent.parsed, ent.seat, int(forced_action), int(seed), list(eidx), int(max_turns)))

        if not device_jobs:
            if return_gpu_leaves:
                return {
                    "outcomes": outcomes,
                    "leaf_obs": torch.empty((0, 1012, 34), dtype=torch.float16, device=self.device),
                    "leaf_priv51": torch.empty((0, 51, 34), dtype=torch.float16, device=self.device),
                    "leaf_job_idx": torch.empty((0,), dtype=torch.int32, device=self.device),
                }
            return {
                "outcomes": outcomes,
                "leaf_obs": np.empty((0, 1012, 34), dtype=np.float16),
                "leaf_priv51": np.empty((0, 51, 34), dtype=np.float16),
                "leaf_job_idx": np.empty((0,), dtype=np.int32),
            }

        sub_weights = None
        if seat_weights is not None:
            if len(valid_orig_idx) == n_total:
                sub_weights = seat_weights
            elif isinstance(seat_weights, torch.Tensor):
                sub_weights = seat_weights[valid_orig_idx]
            else:
                sub_weights = np.asarray(seat_weights, dtype=np.float32)[valid_orig_idx]

        prev_cap = self.sim.capacity
        if batch_size is not None:
            self.sim.capacity = min(int(batch_size), self.sim._max_batch())
        try:
            res = self.sim.run_truncated(
                engines,
                device_jobs,
                seat_weights=sub_weights,
                return_gpu_leaves=return_gpu_leaves,
            )
        finally:
            self.sim.capacity = prev_cap

        for local_i, orig_i in enumerate(valid_orig_idx):
            outcomes[orig_i] = res["outcomes"][local_i]

        if len(valid_orig_idx) == n_total:
            leaf_job_idx = res["leaf_job_idx"]
        else:
            orig_map = np.asarray(valid_orig_idx, dtype=np.int32)
            if return_gpu_leaves:
                map_t = torch.as_tensor(orig_map, device=self.device, dtype=torch.int32)
                leaf_job_idx = map_t[res["leaf_job_idx"].long()]
            else:
                leaf_job_idx = orig_map[res["leaf_job_idx"]]

        return {
            "outcomes": outcomes,
            "leaf_obs": res["leaf_obs"],
            "leaf_priv51": res["leaf_priv51"],
            "leaf_job_idx": leaf_job_idx,
        }
