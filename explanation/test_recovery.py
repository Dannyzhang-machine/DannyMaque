"""Regression coverage for the interrupted server queues."""
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np

from clone_styles import _extract_cohort_samples
from reader import RiskAwareReader
from test_explanation import _sample_real_obs


class RecoveryTests(unittest.TestCase):
    def test_reader_seed_is_deterministic(self):
        # No RNG is used by the frozen greedy reader.
        reader = object.__new__(RiskAwareReader)
        reader.seed(123)
        reader.seed(456)
        self.assertEqual(reader.__dict__, {})

    def test_cohort_replay_uses_boolean_pass_property(self):
        events = [
            dict(type="start_game", names=["target", "b", "c", "d"]),
            dict(type="dahai", actor=1, pai="1m", tsumogiri=True),
            dict(type="tsumo", actor=2, pai="2m"),
        ]
        obs = np.zeros((1012, 34), np.float32)
        mask = np.zeros(46, bool)
        mask[[38, 45]] = True
        class State:
            def __init__(self, seat): pass
            def update(self, raw):
                from types import SimpleNamespace
                return SimpleNamespace(can_pass=True)
            def encode_obs(self, *args): return obs, mask
        from types import SimpleNamespace
        lib = SimpleNamespace(state=SimpleNamespace(PlayerState=State))
        with patch("clone_styles.load_libriichi", return_value=lib), patch(
            "clone_styles.iter_tar_games", return_value=iter([(None, None, events)])
        ):
            o, m, a, n = _extract_cohort_samples([Path("fixture.tar")], {"target"}, 1, 10)
        self.assertEqual(a.tolist(), [45])
        self.assertEqual(n, 1)
        self.assertTrue(m[0, a[0]])


if __name__ == "__main__":
    unittest.main()
