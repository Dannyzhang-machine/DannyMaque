"""Device-resident KyokuSim interface supporting:
- Legacy full-kyoku rollouts (`DeviceSim.run`)
- Truncated H-turn rollouts + 51-row privileged leaf export (`DeviceSim.run_truncated`)
- Native single goal-conditioned (`w`) policy forward inside CUDA Graphs
- Dynamic early-exit loop checking
- In-GPU ChaCha12 wall shuffling (with wall_shuffle binary fallback)
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from check_kernel import Driver  # noqa: E402

KINDS = ("dahai", "chi", "pon", "daiminkan", "ankan", "kakan", "dora", "reach", "reach_accepted", "tsumo")
KAN_SELECT_ROW = 870

_FALLBACK_GRAPH_LOCK = threading.RLock()
_FALLBACK_STREAMS: dict[int, torch.cuda.Stream] = {}


def _graph_sync_primitives(device: torch.device):
    """Reuse mjselfplay.engines CUDA_GRAPH_LOCK / capture_stream when available."""
    eng = sys.modules.get("mjselfplay.engines")
    if eng is not None and hasattr(eng, "CUDA_GRAPH_LOCK") and hasattr(eng, "capture_stream"):
        return eng.CUDA_GRAPH_LOCK, eng.capture_stream(device)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _FALLBACK_STREAMS.get(dev_idx)
    if stream is None:
        stream = _FALLBACK_STREAMS[dev_idx] = torch.cuda.Stream(device)
    return _FALLBACK_GRAPH_LOCK, stream


def tile(t: str) -> int:
    if t in ("5mr", "5pr", "5sr"):
        return 34 + "mps".index(t[1])
    if len(t) == 1:
        return 27 + "ESWNPFC".index(t)
    return "mps".index(t[1]) * 9 + int(t[0]) - 1


def prefix(lines):
    """Parse MJAI kyoku prefix lines into GPU descriptor, history, base deck, unseen slots & tiles."""
    if not lines:
        raise ValueError("empty kyoku lines")
    start, *events = map(json.loads, lines)
    if start.get("type") != "start_kyoku":
        raise ValueError(f"first event must be start_kyoku, got {start.get('type')!r}")
    deck = np.full(136, -1, dtype=np.int32)
    deck[84:] = [tile(t) for hand in start["tehais"] for t in hand]
    deck[9] = tile(start["dora_marker"])
    live, rinshan, dora = 83, 10, 7
    waiting = False
    history = [[7, -1, -1, int(deck[9]), -1, -1, -1, -1, 0]]
    for e in events:
        kind = e["type"]
        if kind == "tsumo":
            if waiting:
                deck[rinshan] = tile(e["pai"])
                rinshan += 1
                waiting = False
            else:
                deck[live] = tile(e["pai"])
                live -= 1
        elif kind == "dora":
            deck[dora] = tile(e["dora_marker"])
            dora -= 2
        elif kind in ("ankan", "kakan", "daiminkan"):
            waiting = True
        if kind not in KINDS:
            raise ValueError(f"unexpected event type in prefix: {kind!r}")
        val = e.get("dora_marker", e.get("pai"))
        used = [tile(t) for t in e.get("consumed", [])]
        history.append([
            KINDS.index(kind) + 1,
            e.get("actor", -1),
            e.get("target", -1),
            -1 if val is None else tile(val),
            *used,
            *([-1] * (4 - len(used))),
            int(e.get("tsumogiri", False)),
        ])
    total = np.array([4] * 34 + [1] * 3, dtype=np.int32)
    total[[4, 13, 22]] -= 1
    counts = np.bincount(deck[deck >= 0], minlength=37)
    rem = total - counts
    if (rem < 0).any():
        raise ValueError("tile count exceeded 4 in prefix")
    unseen = np.repeat(np.arange(37, dtype=np.int32), rem)
    slots = np.array([*range(live, 13, -1), *range(rinshan, 14), *range(dora, -1, -2), *range(8, -1, -2)], dtype=np.int32)
    if len(slots) != len(unseen):
        raise ValueError(f"unseen tile count mismatch: slots={len(slots)} vs unseen={len(unseen)}")
    desc = [
        0,
        start["oya"],
        4 * "ESWN".index(start["bakaze"]) + start["kyoku"] - 1,
        start["honba"],
        start["kyotaku"],
        *start["scores"],
        int(deck[9]),
        *deck[84:].tolist(),
    ]
    return desc, history, deck, slots, unseen


def _unwrap_model(engine):
    model = getattr(engine, "model", None)
    if model is None and hasattr(engine, "parent"):
        model = getattr(engine.parent, "model", None)
    return model


def _engine_settlement_dim(engine) -> int:
    model = _unwrap_model(engine)
    cfg = getattr(model, "cfg", None)
    return int(getattr(cfg, "settlement_dim", 0) or 0)


def _engine_is_b0_policy(engine) -> bool:
    model = _unwrap_model(engine)
    cfg = getattr(model, "cfg", None)
    return model is not None and getattr(cfg, "arch", None) == "b0"


def _engine_amp(engine) -> bool:
    if hasattr(engine, "amp"):
        return bool(engine.amp)
    parent = getattr(engine, "parent", None)
    if parent is not None and hasattr(parent, "amp"):
        return bool(parent.amp)
    return True


def _engine_default_w(engine, dim: int) -> np.ndarray:
    for obj in (engine, getattr(engine, "parent", None)):
        if obj is None:
            continue
        for attr in ("w", "settlement", "_w", "w_buf"):
            val = getattr(obj, attr, None)
            if val is not None:
                if isinstance(val, torch.Tensor):
                    arr = val.detach().float().cpu().numpy()
                else:
                    arr = np.asarray(val, dtype=np.float32)
                arr = arr.reshape(-1)
                if arr.size >= dim:
                    return arr[:dim].astype(np.float32)
    return np.zeros(dim, dtype=np.float32)


def _analyze_engines(engines):
    """Group engines so multiple seats sharing ONE PolicyModel execute in ONE single batched pass."""
    unique_specs = []  # list of (kind, canonical_engine_or_model_owner, key)
    key_to_pass = {}
    engine_to_pass = []
    w_dim = 0
    for eng in engines:
        if _engine_is_b0_policy(eng):
            model = _unwrap_model(eng)
            sdim = _engine_settlement_dim(eng)
            if sdim > 0:
                kind = "policy_w"
                key = ("policy_w", id(model))
                w_dim = max(w_dim, sdim)
            else:
                kind = "policy"
                key = ("policy", id(model))
            owner = eng.parent if (getattr(eng, "model", None) is None and hasattr(eng, "parent")) else eng
        else:
            kind = "other"
            key = ("other", id(eng))
            owner = eng
        pidx = key_to_pass.get(key)
        if pidx is None:
            pidx = len(unique_specs)
            key_to_pass[key] = pidx
            unique_specs.append((kind, owner, key))
        engine_to_pass.append(pidx)
    return unique_specs, engine_to_pass, w_dim


class DeviceSim:
    def __init__(self, module, shuffle=None, capacity=None, device=None, check_every: int = 8, max_steps: int = 512):
        self.capacity = capacity
        self.module = Path(module)
        self.device = torch.device(device) if device is not None else None
        self.drv = Driver(self.module, device=self.device)
        self.device = self.drv.device
        self.shuffle = str(shuffle) if shuffle is not None else None
        self.check_every = max(1, int(check_every))
        self.max_steps = max(1, int(max_steps))
        self._graph_key = None
        self._cached_engines = ()
        self.graph = None
        self.last_seconds = None
        self.last_steps = 0
        self.last_passes = 0

    def _max_batch(self) -> int:
        return 1024 if self.drv.split else 2048

    def _ensure_graph(self, unique_specs, capacity: int, w_dim: int, truncated_mode: bool, amp: bool):
        graph_key = (tuple(k for _, _, k in unique_specs), capacity, w_dim, truncated_mode, amp)
        if self.graph is not None and self._graph_key == graph_key:
            return
        self.graph = None
        self._graph_key = graph_key
        # Hold strong refs so Python cannot recycle id(model)/id(engine) while cached.
        self._cached_engines = tuple(e for _, e, _ in unique_specs)
        self.last_passes = len(unique_specs)
        device = self.device
        lock, cap_stream = _graph_sync_primitives(device)
        with lock, torch.cuda.device(device):
            self.drv.scratch(capacity)
            self.handles = torch.zeros(capacity, device=device, dtype=torch.int64)
            self.ranks = torch.empty((capacity, 34, 6), device=device, dtype=torch.float32)
            self.status = torch.full((capacity, 10), -1, device=device, dtype=torch.int32)
            self.turns_out = torch.zeros(capacity, device=device, dtype=torch.int32)
            self.order = torch.zeros((capacity, 4), device=device, dtype=torch.int32)
            self.w_seats = torch.zeros((capacity, 4, w_dim), device=device, dtype=torch.float32) if w_dim > 0 else None
            obs = torch.zeros((capacity, 1012, 34), device=device, dtype=torch.float32)
            mask = torch.ones((capacity, 46), device=device, dtype=torch.uint8)
            priv51 = torch.zeros((capacity, 51, 34), device=device, dtype=torch.float32) if truncated_mode else None
            actions = torch.zeros(capacity, device=device, dtype=torch.long)
            rows = torch.arange(capacity, device=device)
            self.buffers = (obs, mask, priv51, actions, rows)

            def infer():
                active_seat = self.status[:, 0].long().clamp(0, 3)
                selected = self.order[rows, active_seat]
                w_active = self.w_seats[rows, active_seat] if self.w_seats is not None else None
                allowed = mask.bool()
                kan_select = obs[:, KAN_SELECT_ROW, 0] > 0.5
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
                    for pass_idx, (kind, engine, _) in enumerate(unique_specs):
                        if kind == "policy_w":
                            logits = engine.model(obs, allowed, kan_select, w=w_active, return_aux=False).float()
                        elif kind == "policy":
                            logits = engine.model(obs, allowed, kan_select).float()
                        else:
                            logits = engine._logits(obs, allowed).float()
                        move = logits.masked_fill(~allowed, -torch.inf).argmax(-1)
                        if pass_idx == 0:
                            actions.copy_(move)
                        else:
                            actions.copy_(torch.where(selected == pass_idx, move, actions))

            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream), torch.inference_mode():
                for _ in range(2):
                    infer()
            torch.cuda.current_stream(device).wait_stream(cap_stream)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_stream, capture_error_mode="thread_local"), torch.inference_mode():
                if truncated_mode:
                    self.drv.kernel(
                        "step_jobs_truncated",
                        capacity,
                        [self.handles, capacity, actions, obs, mask, priv51, self.status, self.turns_out],
                    )
                else:
                    self.drv.kernel("step_jobs", capacity, [self.handles, capacity, actions, obs, mask, self.status])
                if self.drv.split:
                    self.drv.kernel(
                        "sp_candidates", capacity * 64, [self.handles, capacity, self.status, obs, self.ranks], threads=64
                    )
                    self.drv.kernel("sp_finish", capacity * 64, [capacity, self.status, obs, self.ranks], threads=64)
                if truncated_mode:
                    self.drv.kernel("finish_truncated", capacity, [self.handles, capacity, self.status])
                infer()
            self.graph = g

    def _shuffle_on_cpu(self, decks, slots_list, seeds):
        if not self.shuffle:
            raise RuntimeError(
                "Cubin lacks in-GPU start_jobs_seeded and no wall_shuffle binary was provided. "
                "Rebuild cubin with build_device.py."
            )
        inp = "".join(f"{int(sd)} {len(unseen)}\n" for sd, (_, unseen) in zip(seeds, slots_list, strict=True))
        perms = subprocess.run([self.shuffle], input=inp, capture_output=True, text=True, check=True).stdout.splitlines()
        out_decks = []
        for base_deck, (idx, unseen), perm in zip(decks, slots_list, perms, strict=True):
            d = base_deck.copy()
            d[idx] = unseen[json.loads(perm)]
            out_decks.append(d)
        return out_decks

    def _prepare_w_seats(self, engines, raw_orders, seat_weights, w_dim: int, n: int) -> np.ndarray | None:
        if w_dim <= 0:
            return None
        if seat_weights is not None:
            if isinstance(seat_weights, torch.Tensor):
                arr = seat_weights.detach().float().cpu().numpy()
            else:
                arr = np.asarray(seat_weights, dtype=np.float32)
            if arr.shape != (n, 4, w_dim):
                raise ValueError(f"seat_weights shape must be ({n}, 4, {w_dim}), got {arr.shape}")
            return arr
        eng_w = [_engine_default_w(e, w_dim) for e in engines]
        out = np.zeros((n, 4, w_dim), dtype=np.float32)
        for i, players in enumerate(raw_orders):
            for s in range(4):
                out[i, s] = eng_w[players[s]]
        return out

    def _launch_and_loop(self, n: int, descriptors, histories, base_decks, slots_list, seeds,
                         forced, max_turns, remapped_orders, w_arr, truncated_mode: bool):
        device = self.device
        cap = self.status.size(0)
        h_len = max(1, max(map(len, histories)))
        h_np = np.full((n, h_len, 9), -1, dtype=np.int32)
        for i, events in enumerate(histories):
            h_np[i, :len(events)] = events

        with torch.cuda.device(device):
            d_t = torch.as_tensor(np.asarray(descriptors, dtype=np.int32), device=device)
            h_t = torch.as_tensor(h_np, device=device)
            forced_t = torch.as_tensor(np.asarray(forced, dtype=np.int32), device=device)
            mt_t = torch.as_tensor(np.asarray(max_turns, dtype=np.uint32).view(np.int32), device=device)
            order_t = torch.as_tensor(np.asarray(remapped_orders, dtype=np.int32), device=device)

            self.handles.zero_()
            self.order.zero_()
            self.order[:n].copy_(order_t)
            if self.w_seats is not None:
                self.w_seats.zero_()
                if w_arr is not None:
                    self.w_seats[:n].copy_(torch.as_tensor(w_arr, device=device, dtype=torch.float32))
            self.status.fill_(-1)
            self.turns_out.zero_()

            t0 = time.perf_counter()
            if self.drv.has_seeded:
                base_decks_t = torch.as_tensor(np.asarray(base_decks, dtype=np.int32), device=device)
                slots_np = np.zeros((n, 84), dtype=np.int32)
                unseen_np = np.zeros((n, 84), dtype=np.int32)
                n_unseen_np = np.zeros(n, dtype=np.int32)
                for i, (sl, un) in enumerate(slots_list):
                    k = len(un)
                    slots_np[i, :k] = sl
                    unseen_np[i, :k] = un
                    n_unseen_np[i] = k
                slots_t = torch.as_tensor(slots_np, device=device)
                unseen_t = torch.as_tensor(unseen_np, device=device)
                n_unseen_t = torch.as_tensor(n_unseen_np, device=device)
                seeds_t = torch.as_tensor(np.asarray(seeds, dtype=np.uint64).view(np.int64), device=device)
                self.drv.kernel(
                    "start_jobs_seeded",
                    n,
                    [d_t, base_decks_t, slots_t, unseen_t, n_unseen_t, seeds_t,
                     h_t, h_t.size(1), n, forced_t, mt_t, self.handles, self.status],
                )
            else:
                decks = self._shuffle_on_cpu(base_decks, slots_list, seeds)
                deck_t = torch.as_tensor(np.asarray(decks, dtype=np.int32), device=device)
                if truncated_mode:
                    self.drv.kernel(
                        "start_jobs_truncated",
                        n,
                        [d_t, deck_t, h_t, h_t.size(1), n, forced_t, mt_t, self.handles, self.status],
                    )
                else:
                    self.drv.kernel(
                        "start_jobs",
                        n,
                        [d_t, deck_t, h_t, h_t.size(1), n, forced_t, self.handles, self.status],
                    )

            steps_done = 0
            for step_idx in range(1, self.max_steps + 1):
                self.graph.replay()
                steps_done = step_idx
                if step_idx % self.check_every == 0:
                    if not bool((self.status[:n, 0] >= 0).any().item()):
                        break
            # Ensure no handles leak if max_steps was hit with unfinished jobs
            if bool((self.status[:n, 0] >= 0).any().item()):
                self.drv.kernel("release_jobs", n, [self.handles, n])
            torch.cuda.current_stream(device).synchronize()
            self.last_seconds = time.perf_counter() - t0
            self.last_steps = steps_done

    @torch.inference_mode()
    def run(self, engines, jobs, seat_weights=None):
        """Legacy full-kyoku rollout interface matching KyokuSim.run."""
        if not jobs:
            return []
        max_batch = self._max_batch()
        cap = min(self.capacity or len(jobs), max_batch)
        if len(jobs) > cap:
            out = []
            for i in range(0, len(jobs), cap):
                sw = seat_weights[i:i + cap] if seat_weights is not None else None
                out.extend(self.run(engines, jobs[i:i + cap], seat_weights=sw))
            return out

        unique_specs, engine_to_pass, w_dim = _analyze_engines(engines)
        amp = any(_engine_amp(e) for _, e, _ in unique_specs)
        self._ensure_graph(unique_specs, cap, w_dim, truncated_mode=False, amp=amp)

        cache = {}
        descriptors, histories, base_decks, slots_list, seeds, forced, raw_orders, remapped = (
            [], [], [], [], [], [], [], [],
        )
        for lines, seat, candidate, seed, players in jobs:
            key = tuple(lines)
            if key not in cache:
                cache[key] = prefix(key)
            desc, h, deck, inds, unseen = cache[key]
            descriptors.append([seat, *desc[1:]])
            histories.append(h)
            base_decks.append(deck)
            slots_list.append((inds, unseen))
            seeds.append(int(seed))
            forced.append(int(candidate))
            raw_orders.append(players)
            remapped.append([engine_to_pass[p] for p in players])

        n = len(jobs)
        w_arr = self._prepare_w_seats(engines, raw_orders, seat_weights, w_dim, n)
        self._launch_and_loop(
            n, descriptors, histories, base_decks, slots_list, seeds,
            forced, [0] * n, remapped, w_arr, truncated_mode=False,
        )
        result = self.status[:n].cpu().numpy()
        if (result[:, 0] != -1).any():
            raise RuntimeError(f"GPU continuation failed: {np.unique(result[:, 0], return_counts=True)}")
        return [("", r[1:5].tolist(), int(r[5]), bool(r[6]), bool(r[7]), bool(r[8]), int(r[9])) for r in result]

    @torch.inference_mode()
    def run_truncated(self, engines, jobs, seat_weights=None, *, return_gpu_leaves: bool = False):
        """Truncated / mixed H-turn rollout returning dict matching KyokuSim.run_truncated.

        Each item in `jobs` is `(prefix_or_lines, seat, candidate, seed, eidx, max_turns)`,
        where `prefix_or_lines` is either a pre-parsed `(desc, history, deck, slots, unseen)` tuple
        from `prefix(...)` or raw `list[str]` MJAI lines.
        """
        if not self.drv.has_truncated:
            raise RuntimeError("Loaded cubin lacks truncated rollout kernels; rebuild with build_device.py.")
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

        max_batch = self._max_batch()
        cap = min(self.capacity or n_total, max_batch)
        if n_total > cap:
            all_outcomes = []
            leaf_obs_parts = []
            leaf_priv_parts = []
            leaf_jidx_parts = []
            leaf_offset = 0
            for start in range(0, n_total, cap):
                sub_jobs = jobs[start:start + cap]
                sub_w = seat_weights[start:start + cap] if seat_weights is not None else None
                sub = self.run_truncated(engines, sub_jobs, seat_weights=sub_w, return_gpu_leaves=return_gpu_leaves)
                for o in sub["outcomes"]:
                    if o["leaf_idx"] >= 0:
                        o = dict(o)
                        o["leaf_idx"] += leaf_offset
                    all_outcomes.append(o)
                n_leaves = len(sub["leaf_job_idx"])
                if n_leaves > 0:
                    leaf_obs_parts.append(sub["leaf_obs"])
                    leaf_priv_parts.append(sub["leaf_priv51"])
                    leaf_jidx_parts.append(sub["leaf_job_idx"] + start)
                    leaf_offset += n_leaves
            if return_gpu_leaves:
                return {
                    "outcomes": all_outcomes,
                    "leaf_obs": torch.cat(leaf_obs_parts, dim=0) if leaf_obs_parts else torch.empty((0, 1012, 34), dtype=torch.float16, device=self.device),
                    "leaf_priv51": torch.cat(leaf_priv_parts, dim=0) if leaf_priv_parts else torch.empty((0, 51, 34), dtype=torch.float16, device=self.device),
                    "leaf_job_idx": torch.cat(leaf_jidx_parts, dim=0) if leaf_jidx_parts else torch.empty((0,), dtype=torch.int32, device=self.device),
                }
            return {
                "outcomes": all_outcomes,
                "leaf_obs": np.concatenate(leaf_obs_parts, axis=0) if leaf_obs_parts else np.empty((0, 1012, 34), dtype=np.float16),
                "leaf_priv51": np.concatenate(leaf_priv_parts, axis=0) if leaf_priv_parts else np.empty((0, 51, 34), dtype=np.float16),
                "leaf_job_idx": np.concatenate(leaf_jidx_parts, axis=0) if leaf_jidx_parts else np.empty((0,), dtype=np.int32),
            }

        unique_specs, engine_to_pass, w_dim = _analyze_engines(engines)
        amp = any(_engine_amp(e) for _, e, _ in unique_specs)
        self._ensure_graph(unique_specs, cap, w_dim, truncated_mode=True, amp=amp)

        cache = {}
        descriptors, histories, base_decks, slots_list, seeds, forced, max_turns, raw_orders, remapped = (
            [], [], [], [], [], [], [], [], [],
        )
        for pref_or_lines, seat, candidate, seed, players, mt in jobs:
            if isinstance(pref_or_lines, tuple) and len(pref_or_lines) == 5 and not isinstance(pref_or_lines[0], str):
                desc, h, deck, inds, unseen = pref_or_lines
            else:
                key = tuple(pref_or_lines)
                if key not in cache:
                    cache[key] = prefix(key)
                desc, h, deck, inds, unseen = cache[key]
            descriptors.append([int(seat), *desc[1:]])
            histories.append(h)
            base_decks.append(deck)
            slots_list.append((inds, unseen))
            seeds.append(int(seed))
            forced.append(int(candidate))
            max_turns.append(int(mt))
            raw_orders.append(players)
            remapped.append([engine_to_pass[p] for p in players])

        n = n_total
        w_arr = self._prepare_w_seats(engines, raw_orders, seat_weights, w_dim, n)
        self._launch_and_loop(
            n, descriptors, histories, base_decks, slots_list, seeds,
            forced, max_turns, remapped, w_arr, truncated_mode=True,
        )

        obs_buf, _, priv51_buf, _, _ = self.buffers
        status_cpu = self.status[:n].cpu().numpy()
        turns_cpu = self.turns_out[:n].cpu().numpy()

        trunc_indices = np.flatnonzero(status_cpu[:, 0] == -5).astype(np.int32)
        if len(trunc_indices) > 0:
            idx_t = torch.as_tensor(trunc_indices, device=self.device, dtype=torch.long)
            leaf_obs_gpu = obs_buf[idx_t].to(torch.float16)
            leaf_priv51_gpu = priv51_buf[idx_t].to(torch.float16)
            if return_gpu_leaves:
                leaf_obs_out = leaf_obs_gpu
                leaf_priv51_out = leaf_priv51_gpu
                leaf_jidx_out = idx_t.to(torch.int32)
            else:
                leaf_obs_out = leaf_obs_gpu.cpu().numpy()
                leaf_priv51_out = leaf_priv51_gpu.cpu().numpy()
                leaf_jidx_out = trunc_indices
        else:
            if return_gpu_leaves:
                leaf_obs_out = torch.empty((0, 1012, 34), dtype=torch.float16, device=self.device)
                leaf_priv51_out = torch.empty((0, 51, 34), dtype=torch.float16, device=self.device)
                leaf_jidx_out = torch.empty((0,), dtype=torch.int32, device=self.device)
            else:
                leaf_obs_out = np.empty((0, 1012, 34), dtype=np.float16)
                leaf_priv51_out = np.empty((0, 51, 34), dtype=np.float16)
                leaf_jidx_out = np.empty((0,), dtype=np.int32)

        leaf_map = {int(j): li for li, j in enumerate(trunc_indices.tolist())}
        outcomes = []
        for i in range(n):
            r = status_cpu[i]
            code = int(r[0])
            turns = int(turns_cpu[i])
            if code == -1:
                # Natural kyoku end
                scores = r[1:5].tolist()
                kyotaku_left = int(r[5])
                has_hora = bool(r[6])
                can_renchan = bool(r[7])
                has_abortive = bool(r[8])
                free_decisions = int(r[9])
                kyoku_end = ("", scores, kyotaku_left, has_hora, can_renchan, has_abortive, free_decisions)
                outcomes.append({
                    "ok": True,
                    "truncated": False,
                    "leaf_idx": -1,
                    "turns": turns,
                    "scores": scores,
                    "kyoku_end": kyoku_end,
                    "kyotaku_left": kyotaku_left,
                    "has_hora": has_hora,
                    "can_renchan": can_renchan,
                    "has_abortive_ryukyoku": has_abortive,
                    "free_decisions": free_decisions,
                    "error": None,
                })
            elif code == -5:
                # Truncated at H turns
                scores = r[1:5].tolist()
                outcomes.append({
                    "ok": True,
                    "truncated": True,
                    "leaf_idx": leaf_map[i],
                    "turns": int(r[5]),
                    "scores": scores,
                    "kyoku_end": None,
                    "kyotaku_left": int(r[7]),
                    "has_hora": False,
                    "can_renchan": False,
                    "has_abortive_ryukyoku": False,
                    "free_decisions": int(r[6]),
                    "error": None,
                })
            else:
                err_msg = {
                    -2: "GPU prefix replay failed",
                    -3: "GPU continuation step failed",
                }.get(code, f"GPU continuation did not finish (status={code}, max_steps={self.max_steps})")
                outcomes.append({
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
                })

        return {
            "outcomes": outcomes,
            "leaf_obs": leaf_obs_out,
            "leaf_priv51": leaf_priv51_out,
            "leaf_job_idx": leaf_jidx_out,
        }
