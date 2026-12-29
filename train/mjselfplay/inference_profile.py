"""Opt-in timing only; keep inference math and transfer sizes unchanged."""
import threading
import time
from collections import defaultdict

_stats = defaultdict(float)
_lock = threading.Lock()
_installed = False


def add(**values):
    with _lock:
        for key, value in values.items():
            _stats[key] += value


def reset():
    with _lock:
        _stats.clear()


def stats():
    with _lock:
        return dict(_stats)


def install():
    global _installed
    if _installed:
        return
    _installed = True
    import numpy as np
    import torch
    from . import engines

    original_react = engines._EngineBase._react
    original_batch = engines._EngineBase.react_batch

    def react(self, *args, **kwargs):
        cpu, wall = time.thread_time(), time.perf_counter()
        result = original_react(self, *args, **kwargs)
        add(react_cpu=time.thread_time() - cpu, react_wall=time.perf_counter() - wall)
        return result

    def batch(self, *args, **kwargs):
        wall = time.perf_counter()
        result = original_batch(self, *args, **kwargs)
        add(batch_wall_including_gate=time.perf_counter() - wall, batches=1)
        return result

    @torch.inference_mode()
    def forward(self, obs, masks):
        buckets = getattr(self, "buckets", engines.BUCKETS)
        n, top = len(obs), buckets[-1]
        logits, mask_out = [], []
        if not hasattr(self, '_timing_events'):
            self._timing_events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        events = self._timing_events
        for start in range(0, n, top):
            k = min(top, n - start)
            cpu, wall = time.thread_time(), time.perf_counter()
            self.stage_inputs(obs[start:start + k], masks[start:start + k])
            add(stack_cpu=time.thread_time() - cpu, stack_wall=time.perf_counter() - wall)
            size = next(b for b in buckets if b >= k)
            graph, obs_d, mask_d, output = self._graph(size)
            events[0].record()
            obs_d[:k].copy_(self.host_obs[:k], non_blocking=True)
            mask_d[:k].copy_(self.host_mask[:k], non_blocking=True)
            mask_d[k:].fill_(True)
            events[1].record()
            graph.replay()
            events[2].record()
            logits.append(output[:k].clone())
            mask_out.append(mask_d[:k].clone())
            events[3].record()
            torch.cuda.current_stream(self.device).synchronize()
            add(rows=k, h2d_bytes=k * (1012 * 34 * self.host_obs.element_size() + 46), h2d_ms=events[0].elapsed_time(events[1]),
                model_ms=events[1].elapsed_time(events[2]), copy_output_ms=events[2].elapsed_time(events[3]))
        return torch.cat(logits), torch.cat(mask_out)

    engines._EngineBase._react = react
    engines._EngineBase.react_batch = batch
    engines.GraphedForward.__call__ = forward
