"""rl_v6 PolicyModel upgrades: FiLM conditioning, belief/dealin aux heads, checkpoint upgrade, CUDA Graph."""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from mjpolicy.model import (ACTION_SPACE, NEG_INF, PolicyConfig, PolicyModel,  # noqa: E402
                            policy_aux_loss, upgrade_policy_state_dict)

SMALL = dict(channels=32, blocks=4, gn_groups=8, hidden=64, dropout=0.0)


def fake_policy_inputs(B=4, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = (torch.rand(B, 1012, 34, generator=g) < 0.1).float().to(device)
    mask = torch.zeros(B, ACTION_SPACE, dtype=torch.bool, device=device)
    mask[:, :8] = True
    mask[:, 45] = True
    kan_select = torch.zeros(B, dtype=torch.bool, device=device)
    action = torch.randint(0, 8, (B,), generator=g).to(device)
    oracle = torch.zeros(B, 51, 34, dtype=torch.float16, device=device)
    # Opponent 0: 3 copies of tile 5, tenpai
    oracle[:, 0:3, 5] = 1.0
    oracle[:, 7, :] = 1.0
    # Opponent 1: 2 copies of tile 12, not tenpai (1-shanten -> row 8)
    oracle[:, 17:19, 12] = 1.0
    oracle[:, 17 + 8, :] = 1.0
    # Opponent 2: 1 copy of tile 30, tenpai
    oracle[:, 34:35, 30] = 1.0
    oracle[:, 34 + 7, :] = 1.0
    return obs, mask, kan_select, action, oracle


class PolicyV6Test(unittest.TestCase):
    def test_real_policy_checkpoint_loads_and_upgrades_identically(self):
        ckpt_path = REPO / "models" / "policy" / "rl_it240_20261124.pt"
        if not ckpt_path.exists():
            self.skipTest(f"missing {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        orig_cfg = PolicyConfig(**ckpt["config"])
        self.assertEqual(orig_cfg.settlement_dim, 0)
        self.assertFalse(orig_cfg.belief_head)
        self.assertFalse(orig_cfg.dealin_head)
        orig = PolicyModel(orig_cfg).eval()
        orig.load_state_dict(ckpt["model"])

        upgraded, new_cfg = upgrade_policy_state_dict(
            ckpt, settlement_dim=5, film_blocks=8, belief_head=True, dealin_head=True
        )
        upgraded.eval()
        self.assertEqual(new_cfg.settlement_dim, 5)
        self.assertEqual(new_cfg.film_blocks, 8)
        self.assertTrue(new_cfg.belief_head)
        self.assertTrue(new_cfg.dealin_head)

        obs, mask, kan_select, _, _ = fake_policy_inputs(B=3)
        with torch.no_grad():
            base_logits = orig(obs, mask, kan_select)
            # Identity FiLM with w=None
            up_none = upgraded(obs, mask, kan_select)
            torch.testing.assert_close(up_none, base_logits, atol=1e-5, rtol=1e-5)
            # Identity FiLM with non-zero settlement vectors (SYM_RANK, SAINT3, random)
            w = torch.tensor([
                [1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0, 0.0],
                [135 / 255, 65 / 255, -5 / 255, -255 / 255, 10 / 255],
                [0.8, -0.1, -0.3, -0.4, 0.5],
            ], dtype=torch.float32)
            up_w = upgraded(obs, mask, kan_select, w=w)
            torch.testing.assert_close(up_w, base_logits, atol=1e-5, rtol=1e-5)

        # Strict verification rejects broken checkpoints
        broken = {"config": ckpt["config"], "model": {k: v for k, v in ckpt["model"].items() if k != "stem.weight"}}
        with self.assertRaises(RuntimeError):
            upgrade_policy_state_dict(broken)
        extra = {"config": ckpt["config"], "model": {**ckpt["model"], "bogus.weight": torch.zeros(1)}}
        with self.assertRaises(RuntimeError):
            upgrade_policy_state_dict(extra)

    def test_return_aux_false_skips_aux_heads(self):
        torch.manual_seed(0)
        cfg = PolicyConfig(settlement_dim=5, film_blocks=2, belief_head=True, dealin_head=True, **SMALL)
        m = PolicyModel(cfg).eval()
        calls = {"belief_count": 0, "belief_tenpai": 0, "dealin": 0}
        m.belief_count_head.register_forward_hook(lambda *_: calls.__setitem__("belief_count", calls["belief_count"] + 1))
        m.belief_tenpai_head.register_forward_hook(lambda *_: calls.__setitem__("belief_tenpai", calls["belief_tenpai"] + 1))
        m.dealin_head.register_forward_hook(lambda *_: calls.__setitem__("dealin", calls["dealin"] + 1))

        obs, mask, kan_select, _, _ = fake_policy_inputs(B=4)
        w = torch.randn(4, 5)
        with torch.no_grad():
            logits = m(obs, mask, kan_select, w=w, return_aux=False)
            self.assertEqual(tuple(logits.shape), (4, ACTION_SPACE))
            self.assertEqual(calls, {"belief_count": 0, "belief_tenpai": 0, "dealin": 0})

            logits2, aux = m(obs, mask, kan_select, w=w, return_aux=True)
            torch.testing.assert_close(logits2, logits)
            self.assertEqual(calls, {"belief_count": 1, "belief_tenpai": 1, "dealin": 1})
            self.assertEqual(tuple(aux["belief_count"].shape), (4, 3, 34, 5))
            self.assertEqual(tuple(aux["belief_tenpai"].shape), (4, 3))
            self.assertEqual(tuple(aux["dealin_logits"].shape), (4, ACTION_SPACE))
            self.assertTrue(bool((aux["dealin_logits"][~mask] == NEG_INF).all()))

    def test_policy_aux_loss_and_gradients_flow(self):
        from mjvalue.selfview import belief_targets  # noqa: PLC0415

        torch.manual_seed(0)
        cfg = PolicyConfig(settlement_dim=5, film_blocks=2, belief_head=True, dealin_head=True, **SMALL)
        m = PolicyModel(cfg)
        obs, mask, kan_select, action, oracle = fake_policy_inputs(B=4)
        w = torch.randn(4, 5)
        dealin_target = torch.tensor([0, 1, -1, 0], dtype=torch.long)

        # Verify oracle parsing matches mjvalue.selfview.belief_targets
        bt = belief_targets(oracle)
        self.assertEqual(int(bt["count"][0, 0, 5]), 3)
        self.assertEqual(int(bt["count"][0, 1, 12]), 2)
        self.assertEqual(int(bt["count"][0, 2, 30]), 1)
        self.assertEqual(bt["tenpai"][0].tolist(), [1.0, 0.0, 1.0])

        # Gracefully skips dealin when dealin_target is None
        logits, aux = m(obs, mask, kan_select, w=w, return_aux=True)
        loss_no_di, met_no_di = policy_aux_loss(aux, oracle, action=action, dealin_target=None)
        self.assertEqual(met_no_di["dealin_loss"], 0.0)
        self.assertGreater(met_no_di["belief_count_loss"], 0.0)
        self.assertGreater(met_no_di["belief_tenpai_loss"], 0.0)
        self.assertTrue(torch.isfinite(loss_no_di))

        # Full step + gradient flow into FiLM, belief, dealin, and policy head
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        for step in range(2):
            logits, aux = m(obs, mask, kan_select, w=w, return_aux=True)
            aux_loss, met = policy_aux_loss(aux, oracle, action=action, dealin_target=dealin_target)
            pg_loss = -torch.log_softmax(logits, dim=-1).gather(1, action[:, None]).mean()
            total = pg_loss + aux_loss
            opt.zero_grad()
            total.backward()
            self.assertGreater(float(m.film.block_proj.weight.grad.abs().sum()), 0.0)
            self.assertGreater(float(m.film.head_proj.weight.grad.abs().sum()), 0.0)
            self.assertGreater(float(m.belief_count_head[0].weight.grad.abs().sum()), 0.0)
            self.assertGreater(float(m.belief_tenpai_head.weight.grad.abs().sum()), 0.0)
            self.assertGreater(float(m.dealin_head[1].weight.grad.abs().sum()), 0.0)
            if step == 1:
                # After step 0 updates block_proj/head_proj away from 0, FiLM MLP net gets non-zero grad
                self.assertGreater(float(m.film.net[0].weight.grad.abs().sum()), 0.0)
            opt.step()
            self.assertGreater(met["dealin_loss"], 0.0)

        # After FiLM weights move, different w produces different logits
        m.eval()
        with torch.no_grad():
            l1 = m(obs, mask, kan_select, w=torch.ones(4, 5))
            l2 = m(obs, mask, kan_select, w=-torch.ones(4, 5))
            self.assertFalse(torch.allclose(l1, l2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for CUDAGraph test")
    def test_cuda_graph_capture_and_replay_skips_aux(self):
        device = torch.device("cuda")
        torch.manual_seed(0)
        cfg = PolicyConfig(settlement_dim=5, film_blocks=2, belief_head=True, dealin_head=True, **SMALL)
        m = PolicyModel(cfg).to(device).eval()
        # Non-zero FiLM & head weights so output depends meaningfully on obs and w
        with torch.no_grad():
            torch.nn.init.normal_(m.film.block_proj.weight, std=0.05)
            torch.nn.init.normal_(m.film.head_proj.weight, std=0.05)
            torch.nn.init.normal_(m.head[-1].weight, std=0.05)

        aux_calls = [0]
        m.belief_count_head.register_forward_hook(lambda *_: aux_calls.__setitem__(0, aux_calls[0] + 1))
        m.dealin_head.register_forward_hook(lambda *_: aux_calls.__setitem__(0, aux_calls[0] + 1))

        obs_buf, mask_buf, kan_buf, _, _ = fake_policy_inputs(B=8, device=device)
        w_buf = torch.randn(8, 5, device=device)

        # Warmup on side stream
        s = torch.cuda.Stream(device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    _ = m(obs_buf, mask_buf, kan_buf, w=w_buf, return_aux=False)
        torch.cuda.current_stream(device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s), torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out_buf = m(obs_buf, mask_buf, kan_buf, w=w_buf, return_aux=False)

        self.assertEqual(aux_calls[0], 0)

        # Replay with new inputs & new w
        obs_new, mask_new, kan_new, _, _ = fake_policy_inputs(B=8, device=device, seed=7)
        w_new = torch.randn(8, 5, device=device)
        obs_buf.copy_(obs_new)
        mask_buf.copy_(mask_new)
        kan_buf.copy_(kan_new)
        w_buf.copy_(w_new)
        g.replay()
        torch.cuda.synchronize(device)

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            eager = m(obs_new, mask_new, kan_new, w=w_new, return_aux=False)
        torch.testing.assert_close(out_buf, eager, atol=1e-4, rtol=1e-4)
        self.assertEqual(aux_calls[0], 0)


if __name__ == "__main__":
    unittest.main()
