"""Regression tests for the optional conservative CUDA scheduling path."""
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mjselfplay.engines import CUDA_GRAPH_LOCK, PolicyEngine, cuda_work
from mjselfplay import import_deps

import_deps()
from mjpolicy.model import PolicyConfig, PolicyModel


class SerialCudaTest(unittest.TestCase):
    def test_nested_guard_and_exception_release(self):
        # critic and graph capture already own this lock; nesting must not hang.
        with patch.dict(os.environ, {"MJ_SERIAL_CUDA": "1"}), \
                patch("torch.cuda.synchronize") as sync:
            with self.assertRaisesRegex(RuntimeError, "sentinel"):
                with CUDA_GRAPH_LOCK, cuda_work(torch.device("cuda:0")):
                    raise RuntimeError("sentinel")
            sync.assert_called_once_with(torch.device("cuda:0"))
            def other_thread_can_enter():
                acquired = CUDA_GRAPH_LOCK.acquire(blocking=False)
                if acquired:
                    CUDA_GRAPH_LOCK.release()
                return acquired
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertTrue(pool.submit(other_thread_can_enter).result(timeout=2))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_greedy_outputs_match_eager(self):
        model = PolicyModel(PolicyConfig(channels=32, blocks=2, gn_groups=8, hidden=64, dropout=0.0))
        device = torch.device("cuda:0")
        with patch.dict(os.environ, {"MJ_SERIAL_CUDA": "1"}):
            os.environ.pop("MJ_NO_CUDA_GRAPH", None)
            engine = PolicyEngine(model, device, temperature=0.0, amp=False)
            rng = np.random.default_rng(27)
            obs = list(rng.random((5, 1012, 34), dtype=np.float32))
            masks = list(rng.random((5, 46)) < 0.5)
            for mask in masks:
                mask[0] = True
            actual = engine.react_batch(obs, masks, None)
            engine.graphed = None
            expected = engine.react_batch(obs, masks, None)
            self.assertEqual(actual[0], expected[0])
            np.testing.assert_allclose(actual[1], expected[1], rtol=1e-3, atol=1e-3)
            self.assertEqual(actual[2:], expected[2:])


if __name__ == "__main__":
    unittest.main()
