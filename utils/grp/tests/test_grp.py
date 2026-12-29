import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mjgrp.extract import InvalidLog, boundaries_from_events, extract_text, ranks_from_scores  # noqa: E402
from mjgrp.model import (PERM_UTILITY, PERMUTATIONS, RANK_ONEHOT, GRPConfig, GRPModel,  # noqa: E402
                         boundary_features, grp_loss, ranks_to_perm_index)
from mjgrp.preprocess import assign_splits  # noqa: E402


def kyoku(bakaze, k, honba, kyotaku, scores):
    return {"type": "start_kyoku", "bakaze": bakaze, "kyoku": k, "honba": honba, "kyotaku": kyotaku,
            "oya": k - 1, "scores": scores, "dora_marker": "1m", "tehais": [["?"] * 13] * 4}


def make_log(events):
    head = [{"type": "start_game", "names": ["a", "b", "c", "d"], "kyoku_first": 0, "aka_flag": True}]
    return "\n".join(json.dumps(e, separators=(",", ":")) for e in head + events + [{"type": "end_game"}]) + "\n"


GAME = [
    kyoku("E", 1, 0, 0, [25000] * 4),
    {"type": "tsumo", "actor": 0, "pai": "1m"},
    {"type": "reach", "actor": 0},
    {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True},
    {"type": "reach_accepted", "actor": 0},
    {"type": "ryukyoku", "deltas": [3000, -1000, -1000, -1000]},
    {"type": "end_kyoku"},
    kyoku("E", 1, 1, 1, [27000, 24000, 24000, 24000]),
    {"type": "hora", "actor": 2, "target": 1, "deltas": [0, -8300, 9300, 0], "ura_markers": []},
    {"type": "end_kyoku"},
    kyoku("E", 2, 0, 0, [27000, 15700, 33300, 24000]),
    {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
    {"type": "end_kyoku"},
]


class ExtractTest(unittest.TestCase):
    def test_boundaries_ranks_and_scores(self):
        record = extract_text(make_log(GAME))
        np.testing.assert_array_equal(record.boundaries, [
            [0, 0, 0, 250, 250, 250, 250], [0, 1, 1, 270, 240, 240, 240], [1, 0, 0, 270, 157, 333, 240]])
        self.assertEqual(record.final_scores, (27000, 15700, 33300, 24000))
        self.assertEqual(record.rank_by_player, (1, 3, 0, 2))

    def test_leftover_kyotaku_goes_to_top(self):
        events = GAME[:-2] + [{"type": "reach_accepted", "actor": 3},
                              {"type": "ryukyoku", "deltas": [0, 0, 0, 0]}, {"type": "end_kyoku"}]
        record = extract_text(make_log(events))
        self.assertEqual(record.leftover_kyotaku, 1)
        self.assertEqual(record.final_scores, (27000, 15700, 34300, 23000))

    def test_tie_break_by_seat(self):
        self.assertEqual(ranks_from_scores([25000, 25000, 30000, 20000]), (1, 2, 0, 3))

    def test_rejects_missing_reach_accepted(self):
        bad = [e for e in GAME if e["type"] != "reach_accepted"]
        with self.assertRaises(InvalidLog) as ctx:
            extract_text(make_log(bad))
        self.assertIn(ctx.exception.reason, {"settle_sum", "score_continuity"})

    def test_rejects_not_from_east1(self):
        with self.assertRaises(InvalidLog):
            extract_text(make_log(GAME[7:]))

    def test_names_do_not_change_hash(self):
        a = make_log(GAME)
        b = a.replace('"names":["a","b","c","d"]', '"names":["w","x","y","z"]')
        self.assertEqual(extract_text(a).content_hash, extract_text(b).content_hash)

    def test_partial_events_for_inference(self):
        partial = [e for e in GAME[:9]]
        self.assertEqual(boundaries_from_events(partial).shape, (2, 7))


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = GRPModel(GRPConfig(d_model=64, n_layers=2, n_heads=4)).eval()
        for p in self.model.head.parameters():  # 默认零初始化，测试时给随机值
            torch.nn.init.normal_(p, std=0.5)

    def random_games(self, B=3, T=6):
        x = torch.zeros(B, T, 7, dtype=torch.int16)
        x[..., 0] = torch.arange(T).clamp(max=7)
        x[..., 3:] = torch.randint(50, 450, (B, T, 4), dtype=torch.int16)
        return x

    def test_permutation_tables(self):
        self.assertEqual(len(set(PERMUTATIONS)), 24)
        torch.testing.assert_close(RANK_ONEHOT.sum(-1), torch.ones(24, 4))
        torch.testing.assert_close(RANK_ONEHOT.sum(-2), torch.ones(24, 4))
        torch.testing.assert_close(PERM_UTILITY.sum(-1), torch.zeros(24))
        idx = ranks_to_perm_index(torch.tensor([list(p) for p in PERMUTATIONS]))
        self.assertEqual(idx.tolist(), list(range(24)))

    def test_rank_probs_are_distributions(self):
        logits = self.model(self.random_games(), torch.tensor([0, 1, 1]))
        rank_p = self.model.rank_probs(self.model.calibrated_log_probs(logits))
        torch.testing.assert_close(rank_p.sum(-1), torch.ones_like(rank_p.sum(-1)))
        torch.testing.assert_close(rank_p.sum(-2), torch.ones_like(rank_p.sum(-2)))

    def test_causal(self):
        x = self.random_games()
        platform = torch.tensor([0, 1, 0])
        base = self.model(x, platform)
        x2 = x.clone()
        x2[:, 4:, 3:] = 999
        changed = self.model(x2, platform)
        torch.testing.assert_close(base[:, :4], changed[:, :4])
        self.assertFalse(torch.allclose(base[:, 4:], changed[:, 4:]))

    def test_padding_invariance(self):
        x = self.random_games(B=1, T=4)
        long = torch.cat([x, x[:, -1:].expand(1, 3, 7)], dim=1)
        platform = torch.tensor([1])
        torch.testing.assert_close(self.model(x, platform), self.model(long, platform)[:, :4])

    def test_feature_rank_matches_rule(self):
        x = torch.tensor([[[7, 0, 0, 250, 250, 300, 200]]], dtype=torch.int16)
        rank_onehot = boundary_features(x)[0, 0, 10:26].view(4, 4)
        self.assertEqual(rank_onehot.argmax(-1).tolist(), list(ranks_from_scores([25000, 25000, 30000, 20000])))

    def test_mlp_has_no_history(self):
        model = GRPModel(GRPConfig(arch="mlp", d_model=64, n_layers=2)).eval()
        x = self.random_games()
        x2 = x.clone()
        x2[:, 0, 3:] = 100
        torch.testing.assert_close(model(x, torch.tensor([0, 0, 0]))[:, 1:], model(x2, torch.tensor([0, 0, 0]))[:, 1:])

    def test_loss_uniform_at_init(self):
        model = GRPModel(GRPConfig(d_model=64, n_layers=2))
        x = self.random_games()
        loss, stats = grp_loss(model(x, torch.tensor([0, 1, 0])), torch.tensor([0, 5, 23]), torch.tensor([6, 3, 1]),
                               model.perm_utility, utility_weight=0.0)
        self.assertAlmostEqual(stats["nll_sum"].item() / 3, float(np.log(24)), places=4)
        self.assertAlmostEqual(loss.item(), float(np.log(24)), places=4)


class ScoreHeadTest(unittest.TestCase):
    def random_games(self, B=4, T=5):
        g = torch.Generator().manual_seed(42)
        x = torch.zeros(B, T, 7, dtype=torch.int16)
        x[..., 0] = torch.arange(T).clamp(max=7)
        x[..., 3:] = torch.randint(100, 400, (B, T, 4), generator=g, dtype=torch.int16)
        return x

    def test_score_head_init_baseline_and_causality(self):
        torch.manual_seed(0)
        m = GRPModel(GRPConfig(d_model=64, n_layers=2, n_heads=4, score_head=True)).eval()
        x = self.random_games()
        platform = torch.tensor([0, 1, 0, 1])
        logits_only = m(x, platform)
        logits, score_pred = m(x, platform, with_score=True)
        torch.testing.assert_close(logits, logits_only)
        self.assertEqual(tuple(score_pred.shape), (4, 5, 4))
        expected_base = (x[..., 3:7].float() - 250.0) / 100.0
        torch.testing.assert_close(score_pred, expected_base)

        # Give score_head non-zero weights and verify causality
        with torch.no_grad():
            torch.nn.init.normal_(m.score_head.weight, std=0.2)
        _, base_s = m(x, platform, with_score=True)
        x2 = x.clone()
        x2[:, 3:, 3:] = 450
        _, mod_s = m(x2, platform, with_score=True)
        torch.testing.assert_close(base_s[:, :3], mod_s[:, :3])
        self.assertFalse(torch.allclose(base_s[:, 3:], mod_s[:, 3:]))

    def test_score_head_gradients_and_loss(self):
        torch.manual_seed(0)
        m = GRPModel(GRPConfig(d_model=64, n_layers=2, n_heads=4, score_head=True))
        x = self.random_games()
        platform = torch.tensor([0, 1, 0, 1])
        target_perm = torch.tensor([0, 5, 12, 23])
        lengths = torch.tensor([5, 4, 3, 2])
        target_score = torch.randn(4, 4)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        losses = []
        for _ in range(15):
            logits, score_pred = m(x, platform, with_score=True)
            loss, stats = grp_loss(logits, target_perm, lengths, m.perm_utility, utility_weight=1.0,
                                   score_pred=score_pred, target_score=target_score, score_weight=1.0)
            self.assertIn("score_mse_sum", stats)
            opt.zero_grad()
            loss.backward()
            self.assertIsNotNone(m.score_head.weight.grad)
            self.assertGreater(float(m.score_head.weight.grad.abs().sum()), 0.0)
            opt.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], losses[0] * 0.8)

    def test_real_grp_checkpoint_compat_and_with_score(self):
        ckpt_path = ROOT.parents[1] / "models" / "grp" / "grp_v1_20261013.pt"
        if not ckpt_path.exists():
            self.skipTest(f"missing {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = GRPConfig(**ckpt["config"])
        self.assertFalse(cfg.score_head)
        model = GRPModel(cfg).eval()
        model.load_state_dict(ckpt["model"])
        x = self.random_games(B=2, T=4)
        platform = torch.tensor([0, 1])
        logits = model(x, platform)
        logits2, score_pred = model(x, platform, with_score=True)
        torch.testing.assert_close(logits, logits2)
        expected_base = (x[..., 3:7].float() - 250.0) / 100.0
        torch.testing.assert_close(score_pred, expected_base)


class SplitTest(unittest.TestCase):
    def test_time_split_per_platform(self):
        rng = np.random.default_rng(0)
        n = 2000
        platform = np.repeat([0, 1], n // 2).astype(np.uint8)
        date = rng.integers(20230101, 20241231, n).astype(np.int32)
        hashes = [rng.bytes(16) for _ in range(n)]
        split = assign_splits(platform, date, hashes, 0.05, 0.05)
        for p in (0, 1):
            m = platform == p
            self.assertEqual(int((split[m] == 3).sum()), 50)
            self.assertEqual(int(np.isin(split[m], [1, 2]).sum()), 50)
            self.assertLessEqual(date[m & (split == 0)].max(), date[m & (split == 3)].min())


@unittest.skipUnless(os.environ.get("GRP_REAL_DATA_TEST"), "设置 GRP_REAL_DATA_TEST=1 时在真实归档上与 libriichi 对拍")
class RealDataTest(unittest.TestCase):
    def test_crosscheck_first_games(self):
        from mjgrp import preprocess
        out = Path(os.environ.get("TMP", "/tmp")) / "grp_real_test.npz"
        args = ["--limit-per-archive", "300", "--out", str(out), "--workers", "2",
                "--crosscheck-libriichi", str(ROOT.parents[1] / "train" / "mjselfplay")]
        if os.environ.get("GRP_RAW_DIR"):
            args.extend(["--raw", os.environ["GRP_RAW_DIR"]])
        preprocess.main(args)
        manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["libriichi_crosscheck"]["mismatches"], {})


if __name__ == "__main__":
    unittest.main()
