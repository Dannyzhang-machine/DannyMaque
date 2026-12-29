"""One inference queue and one set of CUDA graphs per GPU process."""

from collections import Counter, deque
from concurrent.futures import Future
from functools import partial
import os
import threading
from queue import Empty, Queue
from threading import Thread
import torch


class InferenceService:
    """Native Table and KyokuSim threads submit compact CPU packets.

    The sole dispatcher owns BatchSP's two staging slots. The completion result
    is a Python list independent of the slot, so a slow caller cannot cause
    buffers to be overwritten. No model outputs are cached across requests.
    """

    def __init__(self, arena, sizes):
        self.batch = arena.batch
        self.device = arena.device
        self.requests = Queue(maxsize=16)
        self.stats = Counter()
        self.original = []
        self.failure = None
        self.coalesce = os.getenv("SPB_COALESCE", "1") != "0"
        self.prefetch = os.getenv("SPB_PREFETCH", "1") != "0"
        self.sizes = tuple(sorted(set(sizes)))
        if not self.sizes or not set(self.sizes) <= {8, 16, 32, 64, 128, 256, 512}:
            raise ValueError("invalid graph sizes")
        # Capture in serial before starting any worker, including GRP.
        with torch.cuda.device(self.device):
            for e in arena.engines:
                g = e.graphed
                if len(self.sizes) > 1 and getattr(g, "pool", None) is not None:
                    raise ValueError("multiple sizes require separate graph memory pools")
                with torch.cuda.stream(e.stream):
                    for n in self.sizes:
                        g._graph(n)
            torch.cuda.synchronize(self.device)
        for e in arena.engines:
            self.original.append((e, e.launch_sp, e.react_sp))
            e.launch_sp = partial(self.submit, e, False)
            e.react_sp = partial(self.sync, e, False)
        self.worker = Thread(target=self._serve, name=f"policy-{self.device}", daemon=True)
        self.worker.start()

    def submit(self, engine, root, *args):
        future = Future()
        # Prepared by the calling CPU simulation thread, overlapping the
        # previous GPU batch. Small packets use the normal two-slot pool.
        pinned = None
        if self.prefetch and not root and args[2].nbytes >= 512 * 1024:
            pinned = torch.from_numpy(args[2].view("int32")).pin_memory()
        self.requests.put((future, engine, root, args, pinned, threading.get_ident()))
        return future.result

    def sync(self, engine, root, *args):
        return self.submit(engine, root, *args)()

    def _cost(self, n):
        cap = self.sizes[-1]
        full, tail = divmod(n - 1, cap)
        return full * cap + next(s for s in self.sizes if s > tail)

    def _group(self, first, ready):
        # Never wait for a partner. Always serve the oldest request and
        # borrow only already-queued rows of the same weights and result type.
        group = [first]
        n = len(first[3][1])
        cap = self.sizes[-1]
        if self.coalesce and not first[2] and n % cap:
            for _ in range(len(ready)):
                other = ready.popleft()
                k = len(other[3][1])
                # A final partial graph may be filled by the beginning of a
                # longer request. Do not join two full packets just to copy them.
                if (len(group) < 4 and other[1] is first[1] and not other[2]
                        and n+k <= 4*cap and (other[3][3] is None) == (first[3][3] is None)
                        and (n+k <= cap or self._cost(n+k) < self._cost(n)+self._cost(k))):
                    group.append(other)
                    n += k
                else:
                    ready.append(other)
        return group, n

    def _serve(self):
        pending = deque()
        ready = deque()
        stopping = False

        def fail(group, exc):
            self.failure = exc
            for req in group:
                if not req[0].done():
                    req[0].set_exception(exc)

        def finish():
            group, collect = pending.popleft()
            try:
                actions = collect()
                offset = 0
                if len(actions) != sum(len(req[3][1]) for req in group):
                    raise RuntimeError("wrong action count for merged batch")
                for req in group:
                    end = offset + len(req[3][1])
                    req[0].set_result(actions if len(group) == 1 else actions[offset:end])
                    offset = end
            except BaseException as exc:
                fail(group, exc)

        while True:
            if len(pending) == len(self.batch.slots):
                finish()
            while not stopping and len(ready) < self.requests.maxsize:
                try:
                    req = self.requests.get(block=not pending and not ready)
                except Empty:
                    break
                if req is None:
                    stopping = True
                else:
                    ready.append(req)
            if not ready:
                if pending:
                    finish()
                    continue
                return
            group, n = self._group(ready.popleft(), ready)
            future, engine, root, args, pinned, _ = group[0]
            if root:
                # A synchronous return advances the slot index too.
                while pending:
                    finish()
            if self.failure is not None:
                fail(group, self.failure)
                continue
            try:
                self.stats["calls"] += 1
                self.stats["rows"] += n
                cost = self._cost(n)
                self.stats["padding"] += cost - n
                self.stats["prefetched"] += sum(r[4] is not None for r in group)
                if len(group) > 1:
                    self.stats["merged"] += len(group) - 1
                    self.stats["cross_thread"] += int(len({r[5] for r in group}) > 1)
                    self.stats["saved_rows"] += sum(self._cost(len(r[3][1])) for r in group) - cost
                if root:
                    future.set_result(self.batch.react(engine, *args, root_policy=True, sizes=self.sizes))
                else:
                    extra = [(r[3], r[4]) for r in group[1:]]
                    collect = self.batch.react(engine, *args, async_result=True,
                                               sizes=self.sizes, pinned=pinned, extra=extra)
                    pending.append((group, collect))
            except BaseException as exc:
                # Fail all current and subsequent producers instead of leaving
                # a Rust callback waiting for a future from a dead thread.
                fail(group, exc)

    def close(self):
        self.requests.put(None)
        self.worker.join()
        for e, launch, react in self.original:
            e.launch_sp, e.react_sp = launch, react
        self.original.clear()
