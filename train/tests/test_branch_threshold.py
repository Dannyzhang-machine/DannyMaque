"""Threshold selection and PPO integration. Runs without CUDA or model weights."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mjselfplay.branch import DEFAULT_BRANCH, select_positions, branch_targets
from mjselfplay.branch_selection import select_rollouts
from mjselfplay.ppo import ppo_loss
from mjselfplay.train_rl import load_config_with_sections


def batch(rows):
    p = torch.zeros(len(rows), 46)
    # Noncontiguous action IDs, illegal actions and ties at the cutoff.
    for i, row in enumerate(rows):
        p[i, (torch.arange(len(row)) * 7 + 3) % 46] = torch.tensor(row, dtype=p.dtype)
    top_p, top_a = p.topk(46)
    return dict(top_a=top_a, top_p=top_p, mask=p > 0, action=top_a[:, 0],
                at_turn=torch.zeros(len(p)), shanten=torch.ones(len(p)),
                logp_old=top_p[:, 0].log(), logits_ref=p.clamp_min(1e-12).log())


def choose(b, **overrides):
    cfg = dict(DEFAULT_BRANCH, max_cands=None, k=8, control_fraction=.05,
               explore_fraction=.05, p_min=.05, result_only=True, budget_jobs=100000)
    return select_positions(b, dict(cfg, **overrides), np.random.default_rng(17))


class SelectionTest(unittest.TestCase):
    def test_config(self):
        configs = sorted((ROOT / "configs" / "scoring").glob("L*.json")) + [ROOT / "configs/rl_threshold.json"]
        for path in configs:
            bc = load_config_with_sections(path, [])["branch"]
            self.assertIsNone(bc["max_cands"])
            self.assertEqual((bc["p_min"], bc["control_fraction"], bc["explore_fraction"], bc["k"]),
                             (.05, .05, .05, 8))

    def test_no_cap_and_boundary(self):
        b = batch([[.05]*20, [.95, .05], [.95001, .04999], [1.0], [.20]*5])
        sel = choose(b, explore_fraction=0)
        counts = dict(zip(sel["rows"], (sel["cand"] >= 0).sum(1)))
        self.assertEqual(counts, {0: 20, 1: 2, 4: 5})
        self.assertFalse(sel["audit"].any())
        self.assertFalse(sel["explore"].any())
        self.assertFalse(len(choose(batch([[.99, .01]]*100))["rows"]))
        self.assertFalse(len(choose(batch([[.05]*20]), budget_jobs=159)["rows"]))
        self.assertEqual(choose(batch([[.05]*20]), budget_jobs=160)["cand"].shape, (1, 20))

    def test_audit_and_exploration(self):
        b = batch([[.3, .2, .2, .15, .1, .03, .02]]*95 + [[.99, .01]]*500 + [[1.]]*10)
        sel = choose(b, explore_fraction=1)
        self.assertEqual(sel["control_selected"], 5)
        self.assertEqual(sel["explore_selected"], 95)
        self.assertEqual(sel["cand"].shape, (100, 6))
        for i, r in enumerate(sel["rows"]):
            c = sel["cand"][i]
            chosen = c[c >= 0]
            self.assertEqual(len(set(chosen)), len(chosen))
            self.assertTrue(b["mask"][r, chosen].all())
            if sel["audit"][i]:
                self.assertTrue(95 <= r < 595)
                self.assertEqual(len(chosen), 2)
                self.assertFalse(sel["explore"][i].any())
            else:
                self.assertTrue(sel["explore"][i, 5])
                self.assertIn(chosen[5], (38, 45))
        # Probabilities must follow action IDs, not the rank of a random extra.
        u = np.broadcast_to(np.arange(6, dtype=np.float32)[None, :, None], (100, 6, 8)).copy()
        stats = branch_targets(b, sel, {"u": u}, .1)
        self.assertEqual(stats["positions"], 95)
        self.assertFalse(b["roll_mask"][95:].any())
        p = b["logits_ref"].exp()
        torch.testing.assert_close(b["roll_w"][:95], p[:95].gather(1, b["roll_cand"][:95]))
        logits = b["logits_ref"].clone().requires_grad_(True)
        loss, _ = ppo_loss(logits, b, torch.zeros(len(p)), temperature=1., clip=.2, kl_coef=0., ent_coef=0.)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad[:95].abs().sum(1) > 0).all())
        self.assertFalse(logits.grad[95:].any())

    def test_budget_and_repeatability(self):
        b = batch([[.5, .25, .2, .04, .01]]*400 + [[.98, .02]]*400)
        sel = choose(b, budget_jobs=2400)
        self.assertLessEqual((sel["cand"] >= 0).sum()*8, 2400)
        self.assertTrue(((sel["cand"][~sel["audit"]] >= 0).sum(1) >= 3).all())
        again = choose(b, budget_jobs=2400)
        for field in ("rows", "cand", "audit", "explore"):
            np.testing.assert_array_equal(sel[field], again[field])

    def test_frozen_masks(self):
        p = np.array([[.4, .2, .2, .1, .05, .03, .02]]*95 + [[.97, .03, 0, 0, 0, 0, 0]]*100)
        rows, inc, cand, audit, extra = select_rollouts(p, p>0, np.random.default_rng(5), 16, explore_fraction=1.)
        self.assertEqual((len(rows), audit.sum(), extra.sum()), (100, 5, 95))
        self.assertTrue((inc <= 1).all())
        self.assertTrue(cand[~audit, :5].all())
        self.assertFalse((cand & (p[rows] == 0)).any())
        self.assertTrue((cand[audit].sum(1) == 2).all())
        self.assertFalse((extra & (p[rows] >= .05)).any())


if __name__ == "__main__":
    unittest.main()
