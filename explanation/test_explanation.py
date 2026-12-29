"""Unit tests for the redesigned 5-stage explanation experiment suite.

Run: python -m unittest discover -s explanation -v
"""
from __future__ import annotations

import json
import unittest

import numpy as np
import torch

from common import (
    ALL_KAWA_SLICE,
    KAWA_OVERVIEW_SLICE,
    LAST_TEDASHI_SLICE,
    RIICHI_ACCEPTED_SLICE,
    RIICHI_SUTEHAI_SLICE,
    TILES_SEEN_ROW,
    apply_obs_mask,
    genbutsu_from_obs,
    load_libriichi,
    opp_riichi_from_obs,
    utilities,
)
from continuations import new_deal
from deception import _cost_strata, find_order_swaps
from luck import curves
from predict import PredictorConfig, RiverPredictor, _binary_kl_from_logits
from reader import choose_action_from_probs
from tables import discard_values, offense


def _sample_real_obs():
    lib = load_libriichi()
    st = lib.state.PlayerState(0)
    ev = [
        {
            "type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
            "scores": [25000] * 4, "dora_marker": "1m",
            "tehais": [["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "E"],
                       ["?"] * 13, ["?"] * 13, ["?"] * 13],
        },
        {"type": "tsumo", "actor": 0, "pai": "E"},
        {"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": True},
        {"type": "tsumo", "actor": 1, "pai": "?"},
        {"type": "reach", "actor": 1},
        {"type": "dahai", "actor": 1, "pai": "5p", "tsumogiri": False},
        {"type": "reach_accepted", "actor": 1},
        {"type": "tsumo", "actor": 2, "pai": "?"},
        {"type": "dahai", "actor": 2, "pai": "9s", "tsumogiri": False},
        {"type": "tsumo", "actor": 3, "pai": "?"},
        {"type": "dahai", "actor": 3, "pai": "C", "tsumogiri": True},
        {"type": "tsumo", "actor": 0, "pai": "W"},
    ]
    for e in ev:
        st.update(json.dumps(e))
    obs, mask = st.encode_obs(4, False)
    return np.asarray(obs, dtype=np.float32), np.asarray(mask, dtype=bool)


class ExplanationTests(unittest.TestCase):
    def test_settlement(self):
        rank, pt = utilities([45200, 28800, 26100, -1100], [0, 1, 2, 3])
        np.testing.assert_allclose(rank, [1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0])
        self.assertEqual(pt.tolist(), [156, 69, -3, -281])

    def test_sp_menzen_never_mindlessly_calls(self):
        obs = np.zeros((1012, 34), dtype=np.float32)
        # Claim opportunity: chi/pon/daiminkan + pass legal -> MUST pass (45), not call!
        mask = np.zeros(46, dtype=bool)
        mask[[38, 39, 40, 41, 42, 45]] = True
        self.assertEqual(offense(obs, mask), 45)
        # Agari legal -> MUST take agari (43)
        mask[43] = True
        self.assertEqual(offense(obs, mask), 43)
        # Riichi legal on own turn -> MUST take riichi (37)
        mask2 = np.zeros(46, dtype=bool)
        mask2[[2, 35, 37]] = True
        self.assertEqual(offense(obs, mask2), 37)
        # Discard choice -> max EV
        obs[-123, 0] = 0.05
        obs[-17, 13] = 1.0
        mask3 = np.zeros(46, dtype=bool)
        mask3[[2, 35]] = True
        self.assertEqual(offense(obs, mask3), 35)
        self.assertAlmostEqual(discard_values(obs)[0][35], 5000.0)

    def test_v4_channel_mask_exactness(self):
        obs, _ = _sample_real_obs()
        l0 = apply_obs_mask(obs, "L0")
        l0_bag = apply_obs_mask(obs, "L0_bag")
        l1 = apply_obs_mask(obs, "L1")

        # L0 zeroes all ordered rivers, unordered kawa_overview, last_tedashi, riichi_sutehai
        self.assertEqual(float(np.abs(l0[ALL_KAWA_SLICE]).sum()), 0.0)
        self.assertEqual(float(np.abs(l0[KAWA_OVERVIEW_SLICE]).sum()), 0.0)
        self.assertEqual(float(np.abs(l0[LAST_TEDASHI_SLICE]).sum()), 0.0)
        self.assertEqual(float(np.abs(l0[RIICHI_SUTEHAI_SLICE]).sum()), 0.0)
        # But preserves conservation (tiles_seen), public riichi state, and hand!
        np.testing.assert_array_equal(l0[TILES_SEEN_ROW], obs[TILES_SEEN_ROW])
        np.testing.assert_array_equal(l0[RIICHI_ACCEPTED_SLICE], obs[RIICHI_ACCEPTED_SLICE])
        np.testing.assert_array_equal(l0[:7], obs[:7])
        self.assertTrue(bool(opp_riichi_from_obs(l0)[0]))

        # L0_bag zeroes ordered rivers & tedashi/riichi_sutehai, but preserves kawa_overview (genbutsu)
        self.assertEqual(float(np.abs(l0_bag[ALL_KAWA_SLICE]).sum()), 0.0)
        self.assertEqual(float(np.abs(l0_bag[LAST_TEDASHI_SLICE]).sum()), 0.0)
        np.testing.assert_array_equal(l0_bag[KAWA_OVERVIEW_SLICE], obs[KAWA_OVERVIEW_SLICE])
        gb = genbutsu_from_obs(l0_bag)
        self.assertTrue(bool(gb[0, 13]))  # opp 1 discarded 5p (id 13)
        self.assertTrue(bool(gb[1, 26]))  # opp 2 discarded 9s (id 26)
        self.assertTrue(bool(gb[2, 33]))  # opp 3 discarded C (id 33)

        # L1 keeps everything untouched
        np.testing.assert_array_equal(l1, obs)

    def test_river_predictor_invariance_and_shapes(self):
        obs, _ = _sample_real_obs()
        obs_pert = obs.copy()
        obs_pert[132:717] = 1.0 - obs_pert[132:717]  # Scramble ordered river completely
        batch = torch.as_tensor(np.stack([obs, obs_pert], axis=0), dtype=torch.float32)

        for lvl in ("L0", "L0_bag", "L1"):
            m = RiverPredictor(PredictorConfig(level=lvl, channels=32, blocks=1, hidden=64, gn_groups=8)).eval()
            with torch.inference_mode():
                out = m.predict_probs(batch)
            self.assertEqual(tuple(out["tenpai"].shape), (2, 3))
            self.assertEqual(tuple(out["waits"].shape), (2, 3, 34))
            self.assertEqual(tuple(out["ron"].shape), (2, 3, 34))
            self.assertEqual(tuple(out["any_ron"].shape), (2, 34))
            if lvl in ("L0", "L0_bag"):
                torch.testing.assert_close(out["ron"][0], out["ron"][1])
                torch.testing.assert_close(out["tenpai"][0], out["tenpai"][1])

    def test_risk_aware_reader_all_three_opponents(self):
        obs = np.zeros((1012, 34), dtype=np.float32)
        obs[15, 0] = 1.0     # rank 1
        obs[26, 27] = 1.0    # self East
        obs[-123, 0] = 0.05  # max EV = 5000
        obs[-17, 0] = 1.0    # 1m has EV 5000
        obs[-17, 8] = 0.8    # 9m has EV 4000
        mask = np.zeros(46, dtype=bool)
        mask[[0, 8]] = True

        # Safe table: picks highest EV (1m = 0)
        ron_safe = np.zeros((3, 34), dtype=np.float32)
        a_safe, _ = choose_action_from_probs(obs, mask, ron_safe, risk_scale=1.0)
        self.assertEqual(a_safe, 0)

        # Make KAMICHA (opp index 2, NOT shimocha!) dangerous on 1m -> must switch to 9m (8)!
        ron_kami = np.zeros((3, 34), dtype=np.float32)
        ron_kami[2, 0] = 0.40
        a_kami, _ = choose_action_from_probs(obs, mask, ron_kami, risk_scale=1.0)
        self.assertEqual(a_kami, 8)

        # Make TOIMEN (opp index 1) dangerous on 1m -> must switch to 9m (8)!
        ron_toi = np.zeros((3, 34), dtype=np.float32)
        ron_toi[1, 0] = 0.40
        a_toi, _ = choose_action_from_probs(obs, mask, ron_toi, risk_scale=1.0)
        self.assertEqual(a_toi, 8)

    def test_order_swap_causal_invariance(self):
        # Minimal valid kyoku where seat 0 holds 1m & 9p at turn 1, discards 1m then 9p.
        log = [
            {"type": "start_game", "names": ["a", "b", "c", "d"]},
            {
                "type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
                "scores": [25000] * 4, "dora_marker": "5m",
                "tehais": [
                    ["1m", "9p", "2m", "3m", "4m", "6m", "7m", "8m", "2p", "3p", "4p", "6p", "7p"],
                    ["1p", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "E", "S", "W"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N"],
                    ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "P", "F", "C", "N"],
                ],
            },
            {"type": "tsumo", "actor": 0, "pai": "8p"},
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
            {"type": "tsumo", "actor": 1, "pai": "N"},
            {"type": "dahai", "actor": 1, "pai": "N", "tsumogiri": True},
            {"type": "tsumo", "actor": 2, "pai": "P"},
            {"type": "dahai", "actor": 2, "pai": "P", "tsumogiri": True},
            {"type": "tsumo", "actor": 3, "pai": "F"},
            {"type": "dahai", "actor": 3, "pai": "F", "tsumogiri": True},
            {"type": "tsumo", "actor": 0, "pai": "2s"},
            {"type": "dahai", "actor": 0, "pai": "9p", "tsumogiri": False},
            {"type": "tsumo", "actor": 1, "pai": "C"},
            {"type": "dahai", "actor": 1, "pai": "C", "tsumogiri": True},
        ]
        swaps = list(find_order_swaps(log, min_turn=0, max_per_game=4))
        self.assertEqual(len(swaps), 1)
        s = swaps[0]
        self.assertEqual((s["a1"], s["a2"]), ("1m", "9p"))
        np.testing.assert_array_equal(s["obs_orig"][TILES_SEEN_ROW], s["obs_swap"][TILES_SEEN_ROW])
        np.testing.assert_array_equal(s["obs_orig"][KAWA_OVERVIEW_SLICE], s["obs_swap"][KAWA_OVERVIEW_SLICE])
        self.assertFalse(np.array_equal(s["obs_orig"][ALL_KAWA_SLICE], s["obs_swap"][ALL_KAWA_SLICE]))

    def test_luck_thresholds_and_ties(self):
        row = curves(np.array([0.0, 0.0]), 4, [4], np.random.default_rng(0), 20)["curve"][0]
        self.assertEqual((row["p_lead"], row["p_tie"]), (0.0, 1.0))
        res = curves(np.array([0.5, 1.5, 0.5, 1.5]), 4, [4, 40], np.random.default_rng(0), 200)
        self.assertIsNotNone(res["thresholds"]["k_80"]["normal"])
        self.assertIsNotNone(res["thresholds"]["k_80"]["chebyshev"])
        self.assertLessEqual(res["thresholds"]["k_80"]["normal"], res["thresholds"]["k_80"]["chebyshev"])

    def test_shared_future_deal(self):
        self.assertEqual(new_deal([4, 2, 1, 210, 260, 280, 240], 112),
                         new_deal([4, 2, 1, 210, 260, 280, 240], 112))

    def test_binary_kl_properties(self):
        z = torch.randn(4, 3, 34)
        kl_same = _binary_kl_from_logits(z, z)
        self.assertAlmostEqual(float(kl_same.abs().max()), 0.0, places=6)
        kl_diff = _binary_kl_from_logits(z + 0.8, z)
        self.assertTrue(bool((kl_diff >= -1e-7).all()))
        self.assertGreater(float(kl_diff.mean()), 0.01)

    def test_deception_cost_strata(self):
        self.assertEqual(_cost_strata(0.0), ["overall", "zero_cost", "low_cost"])
        self.assertEqual(_cost_strata(25.0), ["overall", "low_cost"])
        self.assertEqual(_cost_strata(120.0), ["overall", "costly"])


if __name__ == "__main__":
    unittest.main()
