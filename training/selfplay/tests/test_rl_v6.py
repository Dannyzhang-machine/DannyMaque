"""Comprehensive tests for the rl_v6 continuous multi-settlement + Route 3 compressed branching pipeline."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mjselfplay import REPO, import_deps, load_libriichi  # noqa: E402
from mjselfplay.branch import (  # noqa: E402
    DEFAULT_BRANCH,
    BranchReplayBuffer,
    CompressedBrancher,
    branch_replay_loss,
    branch_targets,
    select_positions,
)
from mjselfplay.critic import DEFAULT_CRITIC, OnlineCritics  # noqa: E402
from mjselfplay.engines import PolicyEngine, load_policy  # noqa: E402
from mjselfplay.labels import attach_model_outputs, encode_logs, load_grp  # noqa: E402
from mjselfplay.league import League, OpponentSpec  # noqa: E402
from mjselfplay.ppo import ppo_loss  # noqa: E402
from mjselfplay.rollout import play_tables  # noqa: E402
from mjselfplay.settlement import (  # noqa: E402
    AVOID_4TH,
    M_LEAGUE,
    PRESETS,
    RAW_PRESETS,
    SAINT3,
    SCORE_HEAVY,
    SYM_RANK,
    TOP_HEAVY,
    TableSchedule,
    normalize_settlement,
    rotate_table_w,
    sample_settlement,
    utility_from_perm_and_score,
    utility_from_perm_probs_and_score,
    utility_from_rank_and_score,
)
from mjselfplay.train_rl import load_config_with_sections  # noqa: E402

import_deps()
from mjpolicy.model import PolicyConfig, PolicyModel, upgrade_policy_state_dict  # noqa: E402
from mjvalue.model import ValueConfig, ValueModel, upgrade_value_state_dict  # noqa: E402

GRP_MODEL = REPO / "models" / "grp" / "grp_v1_20261013.pt"
REAL_POL = REPO / "models" / "policy" / "rl_it240_20261124.pt"
REAL_VG = REPO / "models" / "value" / "vg_v2_20261015.pt"

TINY_V6_POLICY = dict(
    arch="b0", channels=32, blocks=4, gn_groups=8, hidden=64, dropout=0.0,
    settlement_dim=5, film_blocks=2, belief_head=True, dealin_head=True,
)
TINY_V6_VALUE = dict(
    arch="b1", channels=32, blocks=2, gn_groups=8, hidden=64, ev_dim=32, ev_layers=1,
    ev_heads=4, fuse_layers=1, dropout=0.0, oracle_rows=51, glob_dim=10, grp_prior=True,
    score_head=True, settlement_dim=20,
)


def have_libriichi() -> bool:
    try:
        load_libriichi()
        return True
    except ImportError:
        return False


def have_patch6() -> bool:
    try:
        sim = load_libriichi().arena.KyokuSim()
        return hasattr(sim, "prepare_prefixes") and hasattr(sim, "run_truncated")
    except Exception:  # noqa: BLE001
        return False


class SettlementTest(unittest.TestCase):
    def test_normalize_presets_and_scale_invariance(self):
        for name, raw in RAW_PRESETS.items():
            w = normalize_settlement(raw)
            self.assertEqual(w.shape, (5,))
            self.assertAlmostEqual(float(w[:4].mean()), 0.0, places=5, msg=name)
            scale = float(np.sqrt(np.mean(w[:4] ** 2) + (1.5 * w[4]) ** 2))
            self.assertAlmostEqual(scale, 1.0, places=5, msg=name)
            # Positive rescaling produces identical normalized vector
            w2 = normalize_settlement(raw * 255.0)
            np.testing.assert_allclose(w, w2, atol=1e-6)
            # Torch parity
            wt = normalize_settlement(torch.from_numpy(raw))
            np.testing.assert_allclose(w, wt.numpy(), atol=1e-6)
            np.testing.assert_allclose(w, PRESETS[name], atol=1e-6)

        # Explicit sanity check on presets ordering
        for vec in (SYM_RANK, SAINT3, TOP_HEAVY, AVOID_4TH, M_LEAGUE, SCORE_HEAVY):
            self.assertTrue(vec[0] >= vec[1] >= vec[2] >= vec[3])
            self.assertGreaterEqual(float(vec[4]), 0.0)

    def test_sample_settlement_distribution(self):
        rng = np.random.default_rng(42)
        samples = np.stack([sample_settlement(rng) for _ in range(1000)], axis=0)
        self.assertEqual(samples.shape, (1000, 5))
        # Monotonicity and normalization on every single draw
        self.assertTrue(np.all(samples[:, 0] >= samples[:, 1] - 1e-6))
        self.assertTrue(np.all(samples[:, 1] >= samples[:, 2] - 1e-6))
        self.assertTrue(np.all(samples[:, 2] >= samples[:, 3] - 1e-6))
        self.assertTrue(np.all(samples[:, 4] >= 0.0))
        self.assertLess(float(np.abs(samples[:, :4].mean(axis=1)).max()), 1e-5)
        # Anchor coverage: SYM_RANK, SAINT3, M_LEAGUE each appear frequently
        for anchor in (SYM_RANK, SAINT3, M_LEAGUE):
            hits = np.all(np.isclose(samples, anchor[None, :], atol=1e-5), axis=1).sum()
            self.assertGreater(int(hits), 40)
        # Also works with stdlib random.Random
        w_py = sample_settlement(random.Random(7))
        self.assertEqual(w_py.shape, (5,))

    def test_utility_and_rotate_table_w(self):
        rng = np.random.default_rng(0)
        logp = rng.normal(size=(8, 24)).astype(np.float32)
        score = rng.normal(size=(8,)).astype(np.float32)
        w = np.stack([sample_settlement(rng) for _ in range(8)], axis=0)
        u_np = utility_from_perm_and_score(logp, score, w)
        u_pt = utility_from_perm_and_score(torch.from_numpy(logp), torch.from_numpy(score), torch.from_numpy(w))
        np.testing.assert_allclose(u_np, u_pt.numpy(), atol=1e-5)

        probs = torch.softmax(torch.from_numpy(logp), dim=-1)
        u_pr = utility_from_perm_probs_and_score(probs, torch.from_numpy(score), torch.from_numpy(w))
        np.testing.assert_allclose(u_pt.numpy(), u_pr.numpy(), atol=1e-5)

        # Terminal utility exactness
        u_term = utility_from_rank_and_score(0, 35000.0, M_LEAGUE)
        self.assertAlmostEqual(u_term, float(M_LEAGUE[0] + M_LEAGUE[4] * 1.0), places=5)

        # rotate_table_w single & batched, numpy & torch
        sw = np.stack([SYM_RANK, SAINT3, M_LEAGUE, AVOID_4TH], axis=0)
        rot2 = rotate_table_w(sw, 2)
        np.testing.assert_allclose(rot2, np.concatenate([M_LEAGUE, AVOID_4TH, SYM_RANK, SAINT3]))
        rot_b_np = rotate_table_w(np.stack([sw, sw], axis=0), np.array([1, 3]))
        rot_b_pt = rotate_table_w(torch.from_numpy(np.stack([sw, sw], axis=0)), torch.tensor([1, 3]))
        np.testing.assert_allclose(rot_b_np, rot_b_pt.numpy(), atol=1e-6)
        np.testing.assert_allclose(rot_b_np[0, :5], SAINT3)
        np.testing.assert_allclose(rot_b_np[1, :5], AVOID_4TH)

    def test_table_schedule_composition_and_annealing(self):
        sched = TableSchedule(
            anchor_frac_start=0.20, anchor_frac_end=0.05, anchor_anneal_iters=100,
            hetero_frac=0.50, snapshot_table_frac=0.25, snapshot_seats_per_table=1,
        )
        self.assertAlmostEqual(sched.anchor_frac(0), 0.20, places=6)
        self.assertAlmostEqual(sched.anchor_frac(50), 0.125, places=6)
        self.assertAlmostEqual(sched.anchor_frac(100), 0.05, places=6)
        self.assertAlmostEqual(sched.anchor_frac(500), 0.05, places=6)

        ext = [OpponentSpec("m_a", "mortal", "a.pth", 1.0), OpponentSpec("m_eval", "mortal", "e.pth", 1.0, eval_only=True)]
        snaps = ["snap1.pt", "snap2.pt"]
        rng = random.Random(123)
        rosters = sched.sample_batch(2000, rng, iteration=0, external_opponents=ext, snapshots=snaps)
        kinds = [r.kind for r in rosters]
        p_anc = kinds.count("anchor") / len(kinds)
        p_het = kinds.count("hetero") / len(kinds)
        p_hom = kinds.count("homo") / len(kinds)
        self.assertAlmostEqual(p_anc, 0.20, delta=0.03)
        self.assertAlmostEqual(p_het, 0.40, delta=0.04)
        self.assertAlmostEqual(p_hom, 0.40, delta=0.04)
        # Verify hetero has differing weights, homo has identical weights, eval_only never sampled
        for r in rosters:
            self.assertNotEqual(r.anchor_name, "m_eval")
            if r.kind == "homo":
                for s in range(1, 4):
                    np.testing.assert_allclose(r.seat_weights[s], r.seat_weights[0])
            if r.kind == "anchor":
                self.assertEqual(len(r.learner_seats), 1)
            else:
                self.assertGreaterEqual(len(r.learner_seats), 3)
        # Snapshots mixed into self-play tables
        snap_tables = sum(any(role.startswith("snapshot:") for role in r.seat_roles) for r in rosters if r.kind != "anchor")
        self.assertGreater(snap_tables, 200)


class PolicyEngineSettlementTest(unittest.TestCase):
    def _make_nonzero_film_model(self):
        torch.manual_seed(0)
        m = PolicyModel(PolicyConfig(**TINY_V6_POLICY))
        # Perturb FiLM and output head so different w vectors visibly change logits
        with torch.no_grad():
            for name, p in m.named_parameters():
                if "film" in name or "head" in name:
                    p.normal_(std=0.2)
        return m.eval()

    def test_engine_settlement_cpu_and_cuda_graph(self):
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = self._make_nonzero_film_model().to(dev)
        eng = PolicyEngine(model, dev, name="v6", temperature=0.0, amp=False, w=SYM_RANK)

        rng = np.random.default_rng(1)
        obs = list(rng.random((6, 1012, 34), dtype=np.float32))
        masks = list(np.ones((6, 46), dtype=bool))

        _, lp_sym, _, _ = eng.react_batch(obs, masks, None)
        n_graphs_before = len(eng.graphed.graphs) if eng.graphed is not None else 0

        # Mutate w in-place -> MUST reuse existing CUDA Graph (no recapture!) and change output
        eng.set_settlement(SAINT3)
        _, lp_s3, _, _ = eng.react_batch(obs, masks, None)
        if eng.graphed is not None:
            self.assertEqual(len(eng.graphed.graphs), n_graphs_before)

        diff = np.abs(np.asarray(lp_sym) - np.asarray(lp_s3)).max()
        self.assertGreater(float(diff), 1e-3, "Changing settlement w must change PolicyEngine logits")

        # Verify BoundPolicyEngine proxy matches eager model forward exactly without creating extra graphs
        bound = eng.with_settlement(M_LEAGUE, name="mleague_view")
        _, lp_ml, _, _ = bound.react_batch(obs, masks, None)
        if eng.graphed is not None:
            self.assertEqual(len(eng.graphed.graphs), n_graphs_before)
        with torch.inference_mode():
            obs_t = torch.as_tensor(np.stack(obs), device=dev)
            mask_t = torch.as_tensor(np.stack(masks), device=dev)
            ks_t = obs_t[:, 870, 0] > 0.5
            w_t = torch.as_tensor(M_LEAGUE, device=dev)[None, :].expand(6, -1)
            ref_lp = torch.log_softmax(model(obs_t, mask_t, ks_t, w=w_t).float(), dim=-1).cpu().numpy()
        np.testing.assert_allclose(np.asarray(lp_ml), ref_lp, atol=1e-3)


class PPOAuxAndConfigTest(unittest.TestCase):
    def test_rl_v6_config_strict_load(self):
        cfg_path = ROOT / "configs" / "rl_v6.json"
        cfg = load_config_with_sections(cfg_path, [])
        self.assertTrue(cfg["rollout"]["multi_settlement"])
        self.assertEqual(cfg["ppo"]["kl_ref"], "ema")
        self.assertFalse(cfg["ppo"]["eval_vh"])
        self.assertTrue(cfg["branch"]["halving"])
        self.assertEqual(cfg["branch"]["max_turns"], 3)
        self.assertAlmostEqual(cfg["branch"]["anchor_frac"], 0.15)
        self.assertEqual(cfg["branch"]["weighting"], "critical")

    def test_ppo_with_w_aux_and_kl_modes(self):
        torch.manual_seed(0)
        B = 8
        model = PolicyModel(PolicyConfig(**TINY_V6_POLICY))
        ema = PolicyModel(PolicyConfig(**TINY_V6_POLICY)).eval()
        obs = torch.randn(B, 1012, 34)
        oracle = torch.zeros(B, 51, 34)
        oracle[:, 0, 0] = 1.0  # opp 0 holds tile 0
        oracle[:, 7, :] = 1.0  # opp 0 tenpai
        mask = torch.zeros(B, 46, dtype=torch.bool)
        mask[:, :6] = True
        ks = torch.zeros(B, dtype=torch.bool)
        action = torch.randint(0, 6, (B,))
        dealin_t = torch.tensor([0, 1, 0, -1, 0, 1, -1, 0], dtype=torch.long)
        w_self = torch.from_numpy(np.stack([SYM_RANK, SAINT3, M_LEAGUE, AVOID_4TH] * 2, axis=0))

        with torch.no_grad():
            lg_old = model(obs, mask, ks, w=w_self).float()
            lg_ema = ema(obs, mask, ks, w=w_self).float()
            lp_old = torch.log_softmax(lg_old, -1).gather(1, action[:, None]).squeeze(1)

        b = {
            "obs": obs, "oracle": oracle, "mask": mask, "kan_select": ks,
            "action": action, "logp_old": lp_old, "logits_ref": lg_ema,
            "w_self": w_self, "dealin_target": dealin_t,
        }
        adv = torch.randn(B)
        logits, aux = model(obs, mask, ks, w=w_self, return_aux=True)
        loss, stats = ppo_loss(
            logits.float(), b, adv, temperature=1.0, clip=0.2, kl_coef=0.02, ent_coef=0.001,
            aux=aux, aux_belief_coef=0.05, aux_dealin_coef=0.05,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("aux_belief_count_loss", stats)
        self.assertIn("aux_dealin_loss", stats)
        loss.backward()
        # Verify gradients flow into FiLM, belief, and dealin heads
        film_grads = [p.grad for n, p in model.named_parameters() if "film" in n and p.grad is not None]
        belief_grads = [p.grad for n, p in model.named_parameters() if "belief" in n and p.grad is not None]
        dealin_grads = [p.grad for n, p in model.named_parameters() if "dealin" in n and p.grad is not None]
        self.assertTrue(len(film_grads) > 0 and all(torch.isfinite(g).all() for g in film_grads))
        self.assertTrue(len(belief_grads) > 0 and all(torch.isfinite(g).all() for g in belief_grads))
        self.assertTrue(len(dealin_grads) > 0 and all(torch.isfinite(g).all() for g in dealin_grads))

        # kl_ref == "none" (no logits_ref in batch)
        b_no_ref = {k: v for k, v in b.items() if k != "logits_ref"}
        loss_nr, stats_nr = ppo_loss(logits.detach().float(), b_no_ref, adv, temperature=1.0, clip=0.2, kl_coef=0.0, ent_coef=0.0)
        self.assertTrue(torch.isfinite(loss_nr))
        self.assertAlmostEqual(float(stats_nr["kl_ref"]), 0.0, places=6)


class CriticalBranchAndHalvingUnitTest(unittest.TestCase):
    def test_critical_selection_and_top_frac(self):
        n = 20
        top_p = torch.tensor([[0.55, 0.35, 0.10]] * n)
        top_a = torch.tensor([[1, 2, 3]] * n)
        mask = torch.ones(n, 46, dtype=torch.bool)
        at_turn = torch.full((n,), 4, dtype=torch.long)
        shanten = torch.full((n,), 3, dtype=torch.long)
        glob = torch.zeros(n, 10)
        glob[:, 3:7] = torch.tensor([0.25, 0.25, 0.25, 0.25])  # equal scores
        # Row 7 is South 4 close score + late tenpai
        at_turn[7] = 14
        shanten[7] = 0
        glob[7, 0] = 7.0 / 8.0
        cfg = dict(DEFAULT_BRANCH, weighting="critical", halving=True, k0=2, k1=4,
                   budget_jobs=10000, critical_top_frac=0.15, stakes_boost=100.0, critical_south_boost=50.0)
        sel = select_positions({"top_p": top_p, "top_a": top_a, "mask": mask, "at_turn": at_turn,
                                "shanten": shanten, "glob": glob}, cfg, np.random.default_rng(0))
        self.assertEqual(len(sel["rows"]), 3)  # 15% of 20
        self.assertIn(7, sel["rows"].tolist())
        self.assertEqual(sel["n_critical_south"], 1)

    def test_variable_k_branch_targets_and_replay_buffer(self):
        b = {
            "obs": torch.randn(4, 1012, 34),
            "mask": torch.ones(4, 46, dtype=torch.bool),
            "kan_select": torch.zeros(4, dtype=torch.bool),
            "action": torch.zeros(4, dtype=torch.long),
            "top_p": torch.tensor([[0.6, 0.3, 0.1]] * 4),
            "top_a": torch.tensor([[1, 2, 3]] * 4),
            "w_self": torch.from_numpy(np.repeat(SYM_RANK[None, :], 4, axis=0)),
        }
        sel = {"rows": np.array([0, 2]), "cand": np.array([[1, 2, 3], [1, 2, 3]])}
        # Row 0: early-stopped after k0=2 on all 3 cands; Row 2: round 2 on top-2 cands (0,1) with k1=4, cand 2 pruned
        u = np.full((2, 3, 4), np.nan, dtype=np.float32)
        u[0, 0, :2] = [0.5, 0.5]
        u[0, 1, :2] = [0.1, 0.1]
        u[0, 2, :2] = [0.0, 0.0]
        u[1, 0, :4] = [0.2, 0.2, 0.2, 0.2]
        u[1, 1, :4] = [0.4, 0.4, 0.4, 0.4]
        k_exp = np.array([[2, 2, 2], [4, 4, 0]], dtype=np.int32)
        st = branch_targets(b, sel, {"u": u, "k_expected": k_exp}, scale=0.1)
        self.assertEqual(st["positions"], 2)
        self.assertEqual(b["roll_mask"].tolist(), [True, False, True, False])
        self.assertEqual(float(b["roll_w"][2, 2]), 0.0)  # pruned cand has 0 weight
        torch.testing.assert_close((b["roll_w"] * b["roll_adv"]).sum(-1), torch.zeros(4), atol=1e-5, rtol=0)

        # Replay buffer push + sample + loss
        buf = BranchReplayBuffer(max_iters=3)
        buf.push(b)
        self.assertEqual(len(buf), 2)
        rb = buf.sample_batch(2, torch.device("cpu"), np.random.default_rng(0))
        self.assertIsNotNone(rb)
        logits = torch.zeros(2, 46, requires_grad=True)
        rl = branch_replay_loss(logits, rb, clip=0.2)
        self.assertTrue(torch.isfinite(rl))
        rl.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


class WarmstartTest(unittest.TestCase):
    def test_warmstart_dry_run_and_identity(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from warmstart_v6 import build_warmstart  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            torch.manual_seed(0)
            pol_src = PolicyModel(PolicyConfig(arch="b0", channels=32, blocks=4, gn_groups=8, hidden=64, dropout=0.0))
            vg_src = ValueModel(ValueConfig(arch="b1", channels=32, blocks=2, gn_groups=8, hidden=64, ev_dim=32,
                                            ev_layers=1, ev_heads=4, fuse_layers=1, dropout=0.0,
                                            oracle_rows=51, glob_dim=10, grp_prior=True))
            pol_src_p, vg_src_p = tmp / "pol_src.pt", tmp / "vg_src.pt"
            pol_out_p, vg_out_p = tmp / "pol_v6.pt", tmp / "vg_v6.pt"
            torch.save({"model": pol_src.state_dict(), "config": pol_src.cfg.to_dict(), "kind": "policy_rl"}, pol_src_p)
            torch.save({"model": vg_src.state_dict(), "config": vg_src.cfg.to_dict(), "kind": "global_vg"}, vg_src_p)

            res = build_warmstart(
                policy_src=pol_src_p, policy_out=pol_out_p, vg_src=vg_src_p, vg_out=vg_out_p,
                film_blocks=2, device="cpu",
            )
            self.assertTrue(pol_out_p.exists() and vg_out_p.exists())
            pol_v6 = load_policy(pol_out_p, torch.device("cpu"))
            self.assertEqual(pol_v6.cfg.settlement_dim, 5)
            self.assertTrue(pol_v6.cfg.belief_head and pol_v6.cfg.dealin_head)
            # Identity FiLM check at init
            obs = torch.randn(3, 1012, 34)
            mask = torch.ones(3, 46, dtype=torch.bool)
            ks = torch.zeros(3, dtype=torch.bool)
            w = torch.from_numpy(np.stack([SYM_RANK, SAINT3, M_LEAGUE]))
            with torch.inference_mode():
                torch.testing.assert_close(pol_src.eval()(obs, mask, ks), pol_v6(obs, mask, ks, w=w), atol=1e-5, rtol=1e-5)

            ck_vg = torch.load(vg_out_p, map_location="cpu", weights_only=False)
            self.assertEqual(ck_vg["config"]["settlement_dim"], 20)
            self.assertTrue(ck_vg["config"]["score_head"])

    @unittest.skipUnless(REAL_POL.exists() and REAL_VG.exists(), "Real checkpoints not present")
    def test_real_checkpoints_upgrade_and_load(self):
        pol_v6, pol_cfg = upgrade_policy_state_dict(REAL_POL)
        self.assertEqual(pol_cfg.settlement_dim, 5)
        self.assertTrue(pol_cfg.belief_head and pol_cfg.dealin_head)
        vg_v6, vg_cfg = upgrade_value_state_dict(REAL_VG)
        self.assertEqual(vg_cfg.settlement_dim, 20)
        self.assertTrue(vg_cfg.score_head)
        # Legacy load_policy still loads rl_it240 untouched
        pol_legacy = load_policy(REAL_POL, torch.device("cpu"))
        self.assertEqual(pol_legacy.cfg.settlement_dim, 0)


@unittest.skipIf(not (have_libriichi() and GRP_MODEL.exists()), "Requires libriichi and frozen GRP")
class EndToEndV6Test(unittest.TestCase):
    def _save_v6_tiny(self, tmp: Path):
        torch.manual_seed(0)
        pol = PolicyModel(PolicyConfig(**TINY_V6_POLICY))
        vg = ValueModel(ValueConfig(**TINY_V6_VALUE))
        torch.save({"model": pol.state_dict(), "config": pol.cfg.to_dict(), "kind": "policy_rl"}, tmp / "pol_v6.pt")
        torch.save({"model": vg.state_dict(), "config": vg.cfg.to_dict(), "kind": "global_vg"}, tmp / "vg_v6.pt")
        return pol, vg

    def test_four_seat_tables_encode_critic_and_branch(self):
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pol, vg = self._save_v6_tiny(tmp)
            pol, vg = pol.to(dev).eval(), vg.to(dev).eval()
            grp = load_grp(GRP_MODEL, dev)
            league = League([OpponentSpec("opp_pol", "policy", str(tmp / "pol_v6.pt"), weight=1.0, temperature=1.0)])
            sched = TableSchedule(anchor_frac_start=0.34, anchor_frac_end=0.34, anchor_anneal_iters=1, hetero_frac=0.5)
            rng = random.Random(10)
            rosters = [
                sched.sample_roster(rng, 0, external_opponents=None, snapshots=None),
                sched.sample_roster(rng, 0, external_opponents=league.external_opponents(), snapshots=None),
            ]
            # Force one hetero and one anchor for complete coverage
            rosters[0].kind = "hetero"
            rosters[0].seat_weights = np.stack([SYM_RANK, SAINT3, M_LEAGUE, AVOID_4TH], axis=0)
            rosters[0].seat_roles = ("learner", "learner", "learner", "learner")
            rosters[0].learner_seats = (0, 1, 2, 3)

            eng = PolicyEngine(pol, dev, name="learner", temperature=1.0)
            logs, outcomes = play_tables(
                eng, [(rosters[0], 11), (rosters[1], 12)], key=0x1234,
                log_dir=tmp / "logs", league=league, device=dev, slot=0,
            )
            self.assertEqual(len(logs), 2)
            self.assertEqual(len(outcomes), 2)
            self.assertEqual(logs[0].learner_seats, [0, 1, 2, 3])
            self.assertEqual(logs[0].seat_weights.shape, (4, 5))

            b, _labels, st, texts = encode_logs(logs, grp, dev, threads=2, return_texts=True)
            self.assertEqual(len(texts), 2)
            for k in ("w_self", "w_table", "score_end", "u_end", "dealin_target"):
                self.assertIn(k, b)
            self.assertEqual(b["w_self"].shape[1], 5)
            self.assertEqual(b["w_table"].shape[1], 20)
            self.assertTrue(torch.isfinite(b["u_end"]).all())
            self.assertTrue(torch.isfinite(b["score_end"]).all())

            # attach_model_outputs with eval_vh=False
            attach_model_outputs(
                b, policy=pol, reference=None, vg=vg, vh=None, temperature=1.0,
                autocast_dtype=None, chunk=256, top_k=3, eval_vh=False,
            )
            self.assertIn("u_vg", b)
            self.assertIn("vg_v_score", b)
            self.assertNotIn("u_vh", b)
            self.assertNotIn("logits_ref", b)

            # OnlineCritics with w_table + score_head + train_vh=False
            ccfg = dict(DEFAULT_CRITIC, device=str(dev), human_fraction=0.0, selfplay_fraction=1.0,
                        batch=128, score_weight=0.25, train_vh=False)
            critics = OnlineCritics(tmp / "vg_v6.pt", None, ccfg, seed=0, base=tmp, fallback_device=dev)
            critics.submit(b)
            cst = critics.sync(vg, None)
            self.assertIn("selfplay", cst)
            self.assertGreater(cst["selfplay"]["samples"], 0)
            self.assertTrue(np.isfinite(cst["selfplay"]["vg_td_kl"]))

            # CompressedBrancher (2-stage halving + truncated H=3 + V_g leaf + 15% full anchor)
            bcfg = dict(
                DEFAULT_BRANCH, enabled=True, backend="cpu", halving=True, k0=2, k1=4,
                early_stop_gap=0.25, max_turns=3, anchor_frac=0.5, budget_jobs=200,
                max_seconds=60, threads_per_device=1, jobs_per_call=64, weighting="critical",
                critical_top_frac=0.25,
            )
            sel = select_positions(b, bcfg, np.random.default_rng(0))
            self.assertGreater(len(sel["rows"]), 0)
            brancher = CompressedBrancher(bcfg, GRP_MODEL, {dev: pol}, league, [1.0, 1 / 3, -1 / 3, -1.0], vg_models=vg)
            dummy_specs = [OpponentSpec("self", "self", "")] * len(logs)
            res = brancher.run(logs, dummy_specs, b, sel, iteration=0, texts=texts)
            self.assertEqual(res["errors"], 0, res.get("error_examples"))
            self.assertGreater(res["jobs"], 0)
            bt = branch_targets(b, sel, res, scale=0.2)
            self.assertGreater(bt["positions"], 0)
            if have_patch6():
                self.assertGreater(res["leaf_count"], 0)
                if res["leaf_full_n"] > 0:
                    self.assertTrue(np.isfinite(res["leaf_full_bias"]))

            # GPU backend graceful fallback check when cubin/device unavailable
            from unittest.mock import patch  # noqa: PLC0415

            from mjselfplay.gpu_branch import is_available as gpu_is_available  # noqa: PLC0415

            ok_cpu, reason_cpu = gpu_is_available("cpu")
            self.assertFalse(ok_cpu)
            self.assertTrue(len(reason_cpu) > 0)

            bcfg_gpu = dict(bcfg, backend="gpu", budget_jobs=60)
            brancher_gpu = CompressedBrancher(bcfg_gpu, GRP_MODEL, {dev: pol}, league, [1.0, 1 / 3, -1 / 3, -1.0], vg_models=vg)
            with patch("mjselfplay.gpu_branch.GpuBranchBackend.is_available", return_value=(False, "test unavailable")), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res_gpu = brancher_gpu.run(logs, dummy_specs, b, sel, iteration=1, texts=texts)
            self.assertEqual(res_gpu["errors"], 0, res_gpu.get("error_examples"))
            self.assertTrue(any("回退到 CPU" in str(w.message) for w in caught))

    def test_train_rl_v6_full_iteration(self):
        from mjselfplay import train_rl  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._save_v6_tiny(tmp)
            cfg = {
                "models": {
                    "policy_init": str(tmp / "pol_v6.pt"),
                    "reference": None,
                    "vg": str(tmp / "vg_v6.pt"),
                    "vh": None,
                    "grp": str(GRP_MODEL),
                },
                "league": {
                    "opponents": [
                        {"name": "anchor_pol", "kind": "policy", "path": str(tmp / "pol_v6.pt"), "weight": 1.0,
                         "temperature": 1.0},
                    ],
                    "snapshot_weight": 0.25, "self_weight": 0.55,
                },
                "rollout": {
                    "seeds_per_iter": 2, "tables_per_iter": 2, "play_threads": 2,
                    "multi_settlement": True, "anchor_frac_start": 0.5, "anchor_frac_end": 0.5,
                    "anchor_duplicate": False,
                },
                "ppo": {
                    "minibatch": 128, "epochs": 1, "kl_ref": "ema", "kl_coef": 0.02,
                    "ema_decay": 0.9, "aux_belief_coef": 0.05, "aux_dealin_coef": 0.05,
                    "eval_vh": False, "split_noise": False,
                },
                "critic": {
                    "refresh": True, "human_fraction": 0.0, "selfplay_fraction": 1.0,
                    "batch": 128, "score_weight": 0.25, "train_vh": False,
                },
                "branch": {
                    "enabled": True, "backend": "cpu", "halving": True, "k0": 2, "k1": 2,
                    "max_turns": 3, "anchor_frac": 0.5, "budget_jobs": 120, "max_seconds": 60,
                    "weighting": "critical", "critical_top_frac": 0.25,
                    "threads_per_device": 1, "jobs_per_call": 64,
                    "gae_on_uncertain": True, "gae_weight_on_rolled": 0.5, "weight": 0.5,
                    "replay_iters": 2, "replay_weight": 0.25,
                },
                "schedule": {"iterations": 3, "snapshot_every": 1, "eval_every": 1000, "min_ram_gb": 0.0},
            }
            (tmp / "rl_v6_test.json").write_text(json.dumps(cfg), encoding="utf-8")
            train_rl.main(["--config", str(tmp / "rl_v6_test.json"), "--out-dir", str(tmp / "run"), "--max-iters", "2"])
            recs = [json.loads(line) for line in (tmp / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["iteration"] for r in recs], [1, 2])
            for rec in recs:
                self.assertGreater(rec["samples"], 50)
                self.assertTrue(np.isfinite(rec["kl_ref"]) and np.isfinite(rec["policy_loss"]))
                self.assertIn("aux_belief_count_loss", rec)
                self.assertIn("aux_dealin_loss", rec)
                self.assertEqual(rec["branch"]["errors"], 0, rec["branch"].get("error_examples"))
            self.assertIn("selfplay", recs[1]["critic"])
            self.assertTrue((tmp / "run" / "snapshots" / "it00001_ema.pt").exists())


if __name__ == "__main__":
    unittest.main()
