"""CPU-only routing checks. The GPU end-to-end check is check_pipeline.py."""
from collections import Counter
from queue import Queue
import unittest

import numpy as np

if __package__:
    from .inference_service import InferenceService
else:
    from inference_service import InferenceService


class BatchStub:
    slots = (None, None)

    def __init__(self):
        self.calls = []

    def react(self, engine, obs, masks, packet, ref, *, extra=(), root_policy=False, **kwargs):
        rows = list(obs)
        for args, _ in extra:
            rows.extend(args[0])
        self.calls.append((engine, root_policy, len(rows)))
        if root_policy:
            return "root"
        return lambda: rows if engine != "short" else rows[:-1]


class ServiceTest(unittest.TestCase):
    def setUp(self):
        srv = self.srv = InferenceService.__new__(InferenceService)
        srv.batch = BatchStub()
        srv.sizes = (64, 128)
        srv.stats = Counter()
        srv.coalesce, srv.prefetch = True, False
        srv.failure = None
        srv.requests = Queue(maxsize=16)

    def submit(self, engine, rows, root=False):
        return self.srv.submit(engine, root, rows, np.empty((len(rows), 46)), None, None)

    def drain(self):
        self.srv.requests.put(None)
        self.srv._serve()

    def test_scatter(self):
        a, b = object(), object()
        req = [self.submit(a, range(20)), self.submit(b, [9]), self.submit(a, range(20, 35)),
               self.submit(a, [5], True), self.submit(a, range(35, 60))]
        self.drain()
        self.assertEqual([r() for r in req],
                         [list(range(20)), [9], list(range(20, 35)), "root", list(range(35, 60))])
        self.assertEqual(self.srv.batch.calls, [(a, False, 60), (b, False, 1), (a, True, 1)])
        self.assertEqual(self.srv.stats["saved_rows"], 128)

    def test_full_and_partial(self):
        a = object()
        req = [self.submit(a, range(n)) for n in (128, 145, 7, 256)]
        self.drain()
        self.assertEqual([len(r()) for r in req], [128, 145, 7, 256])
        self.assertEqual([n for _, _, n in self.srv.batch.calls], [128, 152, 256])

    def test_bad_response_fails_entire_group(self):
        req = [self.submit("short", [i]) for i in range(3)]
        self.drain()
        for f in req:
            with self.assertRaisesRegex(RuntimeError, "wrong action count"):
                f(timeout=1)


if __name__ == "__main__":
    unittest.main()
