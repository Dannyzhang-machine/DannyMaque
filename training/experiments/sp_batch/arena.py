"""Small adapter for the existing Table API. One instance per process/GPU."""

import os
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
import torch

if __package__:
    from .accelerate import BatchSP, load_extension, RL
else:
    from accelerate import BatchSP, load_extension, RL


class FrozenArena:
    """Model specs use the existing 'policy:PATH' and 'mortal:PATH' formats."""

    def __init__(self, specs, gpu=0, *, verify=False, profile=False, extension=None):
        sys.path.insert(0, str(RL))
        os.environ.setdefault("MJ_FAST_EVAL", "1")
        self.native = load_extension(extension)
        from mjselfplay.evaluate import make_engine

        if not specs:
            raise ValueError("empty model pool")
        self.device = torch.device("cuda", gpu)
        self.lock = threading.Lock()
        self.service = None
        self.producers = None
        self.profile = profile
        with torch.cuda.device(self.device):
            self.batch = BatchSP(self.device, verify, profile)
            self.engines = []
            for i, spec in enumerate(specs):
                if not spec.startswith(("policy:", "mortal:")):
                    raise ValueError("expected policy: or mortal: path")
                agent = make_engine(spec, self.device, "player" + str(i))
                self.batch.attach(agent)
                self.engines.append(agent)
            self.table = self.native.arena.Table()

    def start_service(self, sizes=None, *, workers=1):
        """Call once before launching concurrent CPU simulation threads."""
        if __package__:
            from .inference_service import InferenceService
        else:
            from inference_service import InferenceService
        with self.lock:
            if self.service is not None:
                raise RuntimeError("inference service already running")
            if workers < 1:
                raise ValueError("positive producer count required")
            if sizes is None:
                # Narrow graphs changed B0 logits on both evaluation hosts.
                # The SM86 host also diverged at 256. Keep untested GPUs at 64.
                sm = torch.cuda.get_device_capability(self.device)
                sizes = {(8, 6): (64, 128), (8, 9): (64, 256)}.get(sm, (64,))
            self.service = InferenceService(self, sizes)
            self.lookahead = workers
            if workers > 1:
                self.producers = ThreadPoolExecutor(workers, thread_name_prefix="kyoku")
            return self.service

    def _gate(self):
        return self.lock if self.service is None else nullcontext()

    def play_with_stats(self, seats, seeds):
        """Preserve the input seat and seed order. Each seed is a (wall,key) pair."""
        if not seats or len(seats) != len(seeds):
            raise ValueError("one seed per four-seat game required")
        with self._gate(), torch.cuda.device(self.device):
            return self.table.play_with_stats(self.engines, seats, seeds)

    def prepare_branches(self, hands, positions):
        """Replay once per (hand index, inclusive event index, acting seat)."""
        if not hasattr(self.native.arena, "PrefixCache") or not hasattr(self.native.arena.PrefixCache, "_sp_roots"):
            raise RuntimeError("rebuild the private extension with the PrefixCache sources")
        return self.native.arena.KyokuSim.prepare_prefixes(hands, positions)

    def root_policy(self, cache, model=0, batch=256):
        """Greedy actions, 46 log probabilities and legal masks, in prefix order."""
        if batch < 1 or not len(cache):
            raise ValueError("positive batch and nonempty prefix cache required")
        with self._gate(), torch.cuda.device(self.device):
            parts = []
            for i in range(0, len(cache), batch):
                mask, packet, ref = cache._sp_roots(i, min(i + batch, len(cache)), self.batch.verify)
                obs = np.empty((len(mask), 0, 34), dtype=np.float32)
                if self.service is None:
                    parts.append(self.batch.react(self.engines[model], obs, mask, packet, ref, root_policy=True))
                else:
                    parts.append(self.service.sync(self.engines[model], True, obs, mask, packet, ref))
            return tuple(np.concatenate(part) for part in zip(*parts))

    def run_branches(self, cache, jobs, batch=4096):
        """Jobs are (prefix index, action or -1, wall seed, four model indices).

        Return the same seven fields as KyokuSim.run, including per-job errors.
        """
        if batch < 1:
            raise ValueError("positive batch required")
        def wave(i):
            # Independent boards and agents. Only immutable prefixes and the
            # GPU service are shared. Keep the original wave boundaries.
            with torch.cuda.device(self.device):
                sim = self.native.arena.KyokuSim()
                chunk = [(*j, 0) for j in jobs[i:i + batch]]
                out = sim.run_truncated(cache, chunk, self.engines, batch)
                if len(out["outcomes"]) != len(chunk):
                    raise RuntimeError("incomplete simulation wave")
                return [r["kyoku_end"] if r["ok"] else
                        (r["error"], [0]*4, 0, False, False, False, r["free_decisions"])
                        for r in out["outcomes"]]

        with self._gate():
            results = []
            pending = deque()
            for i in range(0, len(jobs), batch):
                if self.producers is None:
                    results.extend(wave(i))
                else:
                    pending.append(self.producers.submit(wave, i))
                    if len(pending) >= self.lookahead:
                        results.extend(pending.popleft().result())
            while pending:
                results.extend(pending.popleft().result())
            return results

    def close(self):
        with self.lock, torch.cuda.device(self.device):
            if self.producers is not None:
                self.producers.shutdown()
                self.producers = None
            if self.service is not None:
                self.service.close()
                self.service = None
            torch.cuda.synchronize()
            for e in self.engines:
                if hasattr(e, "close"):
                    e.close()
            self.engines.clear()
            self.batch = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
