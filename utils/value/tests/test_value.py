"""场况模型单元测试。

    python -m unittest discover -s tests

需要真实牌谱的测试读取 data/（或环境变量 VALUE_TEST_DATA 指定的目录，如 data_small）里的预处理结果，
没有时跳过。与 Mortal 原始实现的逐样本对拍需要软件里的 libriichi.pyd（仅 Windows 本机），没有时跳过。
"""

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mjvalue import load_ext  # noqa: E402
from mjvalue.model import (ACTION_SPACE, DEFAULT_LOSS_WEIGHTS, ValueConfig, ValueModel, count_parameters,  # noqa: E402
                           value_loss)

SMALL = dict(channels=32, blocks=2, gn_groups=8, hidden=64, ev_dim=32, ev_layers=1, ev_heads=4, fuse_layers=1, dropout=0.0)


def data_dir() -> Path | None:
    for cand in (os.environ.get("VALUE_TEST_DATA"), ROOT / "data", ROOT / "data_small"):
        if cand and (Path(cand) / "value_v1.manifest.json").exists() and (Path(cand) / "games_train.index.npz").exists():
            return Path(cand)
    return None


def real_games(n: int = 3):
    import zstandard  # noqa: PLC0415

    d = data_dir()
    if d is None:
        return []
    with np.load(d / "games_train.index.npz") as idx:
        offs, lens, refs = idx["offsets"], idx["lengths"], idx["game_ref"]
    raw = (d / "games_train.bin").read_bytes()
    dz = zstandard.ZstdDecompressor()
    return [(int(refs[i]), dz.decompress(raw[int(offs[i]):int(offs[i]) + int(lens[i])]).decode())
            for i in range(min(n, len(refs)))]


def fake_batch(B=6, L=12):
    g = torch.Generator().manual_seed(0)
    tokens = torch.zeros(B, L, 8, dtype=torch.uint8)
    tokens[..., 0] = 3
    tokens[..., 2] = torch.randint(1, 38, (B, L), generator=g).to(torch.uint8)
    tokens[..., 3] = 1
    return {"obs": (torch.rand(B, 1012, 34, generator=g) < 0.1).half(), "action": torch.randint(0, 37, (B,), generator=g),
            "kan_select": torch.zeros(B, dtype=torch.bool), "tokens": tokens, "n_tokens": torch.full((B,), L),
            "perm": torch.randint(0, 24, (B,), generator=g), "dphi": torch.randn(B, 4, generator=g) * 0.1,
            "outcome": torch.randint(0, 7, (B,), generator=g), "dscore": torch.randn(B, 4, generator=g) * 0.3,
            "deal_in": torch.tensor([-1, 0, 1, 0, -1, 1][:B])}


class ModelTest(unittest.TestCase):
    def test_default_sizes(self):
        b0, b1 = ValueModel(ValueConfig(arch="b0")), ValueModel(ValueConfig(arch="b1"))
        self.assertTrue(8e6 < count_parameters(b0) < 12e6)
        self.assertTrue(13e6 < count_parameters(b1) < 18e6)

    def test_b1_starts_equal_to_history_free(self):
        """融合门初值为 0：初始化时 B1 的输出与事件 token 无关（从 B0 的行为出发）。"""
        torch.manual_seed(0)
        m = ValueModel(ValueConfig(arch="b1", **SMALL)).eval()
        for head in (m.v_head, m.q_head):
            torch.nn.init.normal_(head.weight, std=0.1)
        b = fake_batch()
        out1 = m(b["obs"], b["action"], b["kan_select"], b["tokens"], b["n_tokens"])
        other = b["tokens"].clone()
        other[..., 2] = (other[..., 2] % 37) + 1
        out2 = m(b["obs"], b["action"], b["kan_select"], other, b["n_tokens"])
        torch.testing.assert_close(out1["v_logits"], out2["v_logits"])
        for layer in m.fuse:
            layer.gate_attn.data.fill_(1.0)
        out3 = m(b["obs"], b["action"], b["kan_select"], other, b["n_tokens"])
        self.assertFalse(torch.allclose(out1["v_logits"], out3["v_logits"]))

    def test_padding_tokens_ignored(self):
        torch.manual_seed(0)
        m = ValueModel(ValueConfig(arch="b1", **SMALL)).eval()
        for layer in m.fuse:
            layer.gate_attn.data.fill_(1.0)
            layer.gate_ffn.data.fill_(1.0)
        torch.nn.init.normal_(m.v_head.weight, std=0.1)
        b = fake_batch()
        n = torch.tensor([3, 5, 12, 1, 7, 2])
        out1 = m(b["obs"], b["action"], b["kan_select"], b["tokens"], n)
        t2 = b["tokens"].clone()
        for i, k in enumerate(n.tolist()):
            t2[i, k:, 2] = 5
        out2 = m(b["obs"], b["action"], b["kan_select"], t2, n)
        torch.testing.assert_close(out1["v_logits"], out2["v_logits"])

    def test_loss_decreases(self):
        torch.manual_seed(0)
        m = ValueModel(ValueConfig(arch="b1", **SMALL))
        b = fake_batch()
        b["u_true"] = m.perm_utility_self[b["perm"]]
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        losses = []
        for _ in range(30):
            out = m(b["obs"], b["action"], b["kan_select"], b["tokens"], b["n_tokens"])
            loss, stats = value_loss(out, b, m.perm_utility_self, DEFAULT_LOSS_WEIGHTS)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        self.assertTrue(np.isfinite(losses).all())
        self.assertLess(losses[-1], losses[0] * 0.7)

    def test_q_all_actions_matches_single(self):
        torch.manual_seed(0)
        m = ValueModel(ValueConfig(arch="b0", **SMALL)).eval()
        torch.nn.init.normal_(m.q_head.weight, std=0.1)
        b = fake_batch()
        tiles, h = m.encode(b["obs"])
        all_q = m.q_from(tiles, h, torch.arange(ACTION_SPACE)[None, :].expand(6, -1))
        one = m.q_from(tiles, h, b["action"])
        torch.testing.assert_close(all_q[torch.arange(6), b["action"]], one)


class TDTest(unittest.TestCase):
    """v2 全局模型：λ-回报与 GRP 先验。"""

    def _traj_batch(self):
        # 两条轨迹：长 3 和长 2
        step = torch.tensor([0, 1, 2, 0, 1])
        length = torch.tensor([3, 3, 3, 2, 2])
        g = torch.Generator().manual_seed(0)
        boot = torch.softmax(torch.randn(5, 24, generator=g), -1)
        end = torch.softmax(torch.randn(5, 24, generator=g), -1)
        end[1:3] = end[0]
        end[4] = end[3]
        return boot, end, step, length

    def test_lambda_extremes(self):
        from mjvalue.td import lambda_targets  # noqa: PLC0415

        boot, end, step, length = self._traj_batch()
        mc = lambda_targets(boot, end, step, length, 1.0)  # λ=1：全部等于局终标签
        torch.testing.assert_close(mc, end)
        td0 = lambda_targets(boot, end, step, length, 0.0)  # λ=0：下一状态的自举值，最后一步为局终标签
        torch.testing.assert_close(td0[[0, 1, 3]], boot[[1, 2, 4]])
        torch.testing.assert_close(td0[[2, 4]], end[[2, 4]])

    def test_lambda_recursion(self):
        from mjvalue.td import lambda_targets  # noqa: PLC0415

        boot, end, step, length = self._traj_batch()
        lam = 0.7
        y = lambda_targets(boot, end, step, length, lam)
        y2 = end[2]
        y1 = (1 - lam) * boot[2] + lam * y2
        y0 = (1 - lam) * boot[1] + lam * y1
        torch.testing.assert_close(y[0], y0)
        torch.testing.assert_close(y.sum(-1), torch.ones(5))

    def test_fuse_gate_init_gives_event_gradient(self):
        """门初值 0 时事件注意力分支（q/kv/proj 与事件编码器）拿不到梯度；fuse_gate_init>0 时能拿到。"""
        b = fake_batch()
        for init, expect in ((0.0, False), (0.1, True)):
            torch.manual_seed(0)
            m = ValueModel(ValueConfig(arch="b1", fuse_gate_init=init, **SMALL))
            tiles, h = m.encode(b["obs"], b["tokens"], b["n_tokens"])  # 输出头零初始化，所以直接对主干特征求梯度
            (tiles.pow(2).sum() + h.pow(2).sum()).backward()
            g = m.fuse[0].proj.weight.grad
            self.assertEqual(bool(g is not None and g.abs().sum() > 0), expect)

    def test_global_model_starts_at_grp(self):
        """输出头零初始化：训练开始时 V_g 与 Q_g 的排列分布恰好等于本局开始时的 GRP。"""
        torch.manual_seed(0)
        m = ValueModel(ValueConfig(arch="b1", oracle_rows=51, glob_dim=10, grp_prior=True, **SMALL)).eval()
        b = fake_batch()
        grp = torch.log_softmax(torch.randn(6, 24), -1)
        out = m(b["obs"], b["action"], b["kan_select"], b["tokens"], b["n_tokens"],
                oracle=(torch.rand(6, 51, 34) < 0.1).half(), glob=torch.rand(6, 10), grp_start=grp)
        torch.testing.assert_close(torch.log_softmax(out["v_logits"], -1), grp)
        torch.testing.assert_close(torch.log_softmax(out["q_logits"], -1), grp)

    def test_td_loss_decreases(self):
        from mjvalue.td import DEFAULT_TD_WEIGHTS, td_loss  # noqa: PLC0415

        torch.manual_seed(0)
        m = ValueModel(ValueConfig(arch="b1", oracle_rows=51, glob_dim=10, grp_prior=True, **SMALL))
        b = fake_batch()
        extra = dict(oracle=(torch.rand(6, 51, 34) < 0.1).half(), glob=torch.rand(6, 10),
                     grp_start=torch.log_softmax(torch.randn(6, 24), -1))
        y = torch.softmax(torch.randn(6, 24) * 2, -1)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        losses = []
        for _ in range(30):
            out = m(b["obs"], b["action"], b["kan_select"], b["tokens"], b["n_tokens"], **extra)
            loss, _ = td_loss(out, b, y, m.perm_utility_self, DEFAULT_TD_WEIGHTS)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], losses[0] * 0.8)


class SelfViewTest(unittest.TestCase):
    """v2 自身视角模型：以冻结 V_g 为目标 + 猜对手手牌辅助头。"""

    def _models(self):
        torch.manual_seed(0)
        teacher = ValueModel(ValueConfig(arch="b1", oracle_rows=51, glob_dim=10, grp_prior=True, **SMALL)).eval()
        with torch.no_grad():  # 让老师偏离 GRP，目标才不平凡
            teacher.v_head.weight.normal_(std=0.5)
            teacher.q_head.weight.normal_(std=0.5)
        student = ValueModel(ValueConfig(arch="b1", glob_dim=10, grp_prior=True, belief_head=True, **SMALL))
        return teacher, student

    def _batch(self):
        b = fake_batch()
        b["oracle"] = (torch.rand(6, 51, 34) < 0.1).half()
        b["glob"] = torch.rand(6, 10)
        b["grp_start"] = torch.log_softmax(torch.randn(6, 24), -1)
        return b

    def test_belief_targets_synthetic(self):
        from mjvalue.selfview import belief_targets  # noqa: PLC0415

        o = torch.zeros(2, 51, 34)
        o[0, 0:3, 5] = 1  # 下家有 3 张牌 5
        o[0, 17 + 7, :] = 1  # 对家 0 向听（听牌）
        o[0, 17 + 15, 9] = 1  # 对家听牌 9
        o[1, 34:38, 30] = 1  # 上家 4 张牌 30
        t = belief_targets(o.half())
        self.assertEqual(int(t["count"][0, 0, 5]), 3)
        self.assertEqual(int(t["count"][1, 2, 30]), 4)
        self.assertEqual(int(t["count"].sum()), 7)
        self.assertEqual(t["tenpai"].tolist(), [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertEqual(float(t["wait"][0, 1, 9]), 1.0)

    def test_student_has_no_oracle_input_and_starts_at_grp(self):
        from mjvalue.selfview import forward_sv  # noqa: PLC0415

        _, student = self._models()
        student.eval()
        b = self._batch()
        out = forward_sv(student, b, None)
        torch.testing.assert_close(torch.log_softmax(out["v_logits"], -1), b["grp_start"])
        self.assertEqual(tuple(out["belief_count"].shape), (6, 3, 34, 5))
        self.assertEqual(tuple(out["belief_wait"].shape), (6, 3, 34))
        self.assertEqual(tuple(out["belief_tenpai"].shape), (6, 3))
        b2 = dict(b, oracle=1 - b["oracle"])  # 改特权观测不影响学生
        torch.testing.assert_close(forward_sv(student, b2, None)["v_logits"], out["v_logits"])

    def test_sv_loss_decreases(self):
        from mjvalue.selfview import DEFAULT_SV_WEIGHTS, SVMetrics, forward_sv, sv_loss, teacher_targets  # noqa: PLC0415

        teacher, student = self._models()
        b = self._batch()
        target = teacher_targets(teacher, b, None)
        opt = torch.optim.AdamW(student.parameters(), lr=3e-3)
        kls = []  # 软标签 CE 的下界是标签熵，所以看 KL(V_g‖V_h) 与猜手牌 CE
        for _ in range(40):
            loss, stats = sv_loss(forward_sv(student, b, None), b, target, student.perm_utility_self, DEFAULT_SV_WEIGHTS)
            opt.zero_grad()
            loss.backward()
            opt.step()
            kls.append(stats[[0, 3]].tolist())
        self.assertLess(kls[-1][0], kls[0][0] * 0.5)
        self.assertLess(kls[-1][1], kls[0][1] * 0.8)
        b.update(at_turn=torch.arange(6) * 3, round_idx=torch.zeros(6, dtype=torch.long), step=torch.arange(6),
                 traj_len=torch.full((6,), 6), end_target=torch.softmax(torch.randn(6, 24), -1))
        acc = SVMetrics(torch.device("cpu"))
        student.eval()
        acc.update(forward_sv(student, b, None), b, target, student.perm_utility_self)
        r = acc.result()
        self.assertGreaterEqual(r["kl_v"], 0.0)
        self.assertIn("belief", r)
        self.assertAlmostEqual(r["select"], r["kl_v"] + r["kl_q"])


class ValueV6Test(unittest.TestCase):
    """rl_v6 ValueModel upgrades: score_head, FiLM (dim 20 & 5->20 tiling), checkpoint upgrade, score TD/SV loss."""

    def test_real_vg_checkpoint_loads_and_upgrades_identically(self):
        from mjvalue.model import upgrade_value_state_dict  # noqa: PLC0415

        ckpt_path = ROOT.parents[1] / "models" / "value" / "vg_v2_20261015.pt"
        if not ckpt_path.exists():
            self.skipTest(f"missing {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        orig_cfg = ValueConfig(**ckpt["config"])
        self.assertFalse(orig_cfg.score_head)
        self.assertEqual(orig_cfg.settlement_dim, 0)
        orig = ValueModel(orig_cfg).eval()
        orig.load_state_dict(ckpt["model"])

        upgraded, new_cfg = upgrade_value_state_dict(ckpt, score_head=True, settlement_dim=20)
        upgraded.eval()
        self.assertTrue(new_cfg.score_head)
        self.assertEqual(new_cfg.settlement_dim, 20)

        b = fake_batch(B=3, L=10)
        extra = dict(
            oracle=(torch.rand(3, 51, 34) < 0.1).half(),
            glob=torch.rand(3, 10),
            grp_start=torch.log_softmax(torch.randn(3, 24), -1),
        )
        with torch.no_grad():
            base = orig(b["obs"], b["action"], b["kan_select"], b["tokens"], b["n_tokens"], **extra)
            for w in (None, torch.randn(3, 20), torch.randn(3, 5)):
                up = upgraded(b["obs"], b["action"], b["kan_select"], b["tokens"], b["n_tokens"], **extra, w=w)
                for key in base:
                    torch.testing.assert_close(up[key], base[key], atol=1e-5, rtol=1e-5)
                self.assertEqual(tuple(up["v_score"].shape), (3,))
                self.assertEqual(tuple(up["q_score"].shape), (3,))
                torch.testing.assert_close(up["v_score"], torch.zeros(3))
                torch.testing.assert_close(up["q_score"], torch.zeros(3))

        # Strict verification rejects broken checkpoints
        broken = {"config": ckpt["config"], "model": {k: v for k, v in ckpt["model"].items() if k != "v_head.weight"}}
        with self.assertRaises(RuntimeError):
            upgrade_value_state_dict(broken)
        extra_ck = {"config": ckpt["config"], "model": {**ckpt["model"], "bogus": torch.zeros(1)}}
        with self.assertRaises(RuntimeError):
            upgrade_value_state_dict(extra_ck)

    def test_value_v6_score_td_sv_loss_and_gradients(self):
        from mjvalue.selfview import DEFAULT_SV_WEIGHTS, forward_sv, sv_loss, teacher_targets  # noqa: PLC0415
        from mjvalue.td import DEFAULT_TD_WEIGHTS, forward_td, td_loss  # noqa: PLC0415

        torch.manual_seed(0)
        vg = ValueModel(ValueConfig(arch="b1", oracle_rows=51, glob_dim=10, grp_prior=True,
                                    score_head=True, settlement_dim=20, **SMALL))
        vh = ValueModel(ValueConfig(arch="b1", glob_dim=10, grp_prior=True, belief_head=True,
                                    score_head=True, settlement_dim=5, **SMALL))
        b = fake_batch(B=6, L=8)
        b["oracle"] = (torch.rand(6, 51, 34) < 0.1).half()
        b["glob"] = torch.rand(6, 10)
        b["grp_start"] = torch.log_softmax(torch.randn(6, 24), -1)
        b["w_table"] = torch.randn(6, 20)
        y = torch.softmax(torch.randn(6, 24), -1)
        score_tgt = torch.randn(6)

        opt_g = torch.optim.AdamW(vg.parameters(), lr=3e-3)
        losses = []
        for step in range(15):
            out = forward_td(vg, b, None)
            loss, _ = td_loss(out, b, y, vg.perm_utility_self, DEFAULT_TD_WEIGHTS,
                              v_score_target=score_tgt, score_weight=1.0)
            opt_g.zero_grad()
            loss.backward()
            self.assertGreater(float(vg.v_score_head.weight.grad.abs().sum()), 0.0)
            self.assertGreater(float(vg.q_score_head.weight.grad.abs().sum()), 0.0)
            if step >= 1:
                # Fresh ValueModel has zero-initialized v_head/q_head/v_score_head/q_score_head,
                # so trunk & FiLM projections receive gradients starting from step 1.
                self.assertGreater(float(vg.film.block_proj.weight.grad.abs().sum()), 0.0)
                self.assertGreater(float(vg.film.head_proj.weight.grad.abs().sum()), 0.0)
            if step >= 2:
                self.assertGreater(float(vg.film.net[0].weight.grad.abs().sum()), 0.0)
            opt_g.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], losses[0] * 0.8)

        # After training, different w produces different outputs
        vg.eval()
        with torch.no_grad():
            o1 = forward_td(vg, dict(b, w_table=torch.ones(6, 20)), None)
            o2 = forward_td(vg, dict(b, w_table=-torch.ones(6, 20)), None)
            self.assertFalse(torch.allclose(o1["v_logits"], o2["v_logits"]))

        # Verify q_score_from matches forward q_score
        vg.eval()
        with torch.no_grad():
            tiles, h = vg.encode(b["obs"], b["tokens"], b["n_tokens"], b["oracle"], b["glob"], w=b["w_table"])
            all_qs = vg.q_score_from(tiles, h, torch.arange(ACTION_SPACE)[None, :].expand(6, -1))
            out_eval = forward_td(vg, b, None)
            torch.testing.assert_close(all_qs[torch.arange(6), b["action"]], out_eval["q_score"])

        # Verify sv_loss with score_weight > 0 and teacher_targets
        tgt = teacher_targets(vg, b, None)
        self.assertIn("v_score", tgt)
        self.assertIn("q_score", tgt)
        b_sv = dict(b, w_table=None, w=torch.randn(6, 5))
        out_h = forward_sv(vh, b_sv, None)
        loss_h, _ = sv_loss(out_h, b_sv, tgt, vh.perm_utility_self, DEFAULT_SV_WEIGHTS, score_weight=1.0)
        loss_h.backward()
        self.assertGreater(float(vh.v_score_head.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(vh.q_score_head.weight.grad.abs().sum()), 0.0)


class RelativePermTest(unittest.TestCase):
    def test_rotation(self):
        from mjgrp.model import PERMUTATIONS  # noqa: PLC0415

        from mjvalue.data import _relative_perm_table  # noqa: PLC0415

        table = _relative_perm_table()
        for s in range(4):
            for k_rel, rel in enumerate(PERMUTATIONS):
                absolute = PERMUTATIONS[table[s, k_rel]]
                for j in range(4):
                    self.assertEqual(absolute[(s + j) % 4], rel[j])


@unittest.skipIf(not real_games(1), "没有预处理数据（data/ 或 VALUE_TEST_DATA）")
class RealGameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ext = load_ext()
        cls.games = real_games(3)

    def test_no_hidden_information_in_tokens(self):
        for _, text in self.games:
            d = self.ext.process_game(text, 0, 0, 0, False)
            for i in range(len(d["action"])):
                t = d["tokens"][i, :d["n_tokens"][i]]
                others_draw = (t[:, 0] == 2) & (t[:, 1] != 0)
                self.assertTrue((t[others_draw, 2] == self.ext.TILE_UNKNOWN).all(), "他家摸到的牌泄漏进了 token")
                self.assertEqual(t[0, 0], 1, "每局 token 以 BOS 开头")

    def test_labels_legal_and_sampling_deterministic(self):
        _, text = self.games[0]
        a = self.ext.process_game(text, 7, 4, 99, True)
        b = self.ext.process_game(text, 7, 4, 99, True)
        c = self.ext.process_game(text, 7, 4, 100, True)
        np.testing.assert_array_equal(a["event_idx"], b["event_idx"])
        np.testing.assert_array_equal(a["obs_f16_bits"], b["obs_f16_bits"])
        self.assertFalse(np.array_equal(a["event_idx"], c["event_idx"]))
        self.assertTrue(a["mask"][np.arange(len(a["action"])), a["action"]].all())
        self.assertLessEqual(np.bincount(a["seat"], minlength=4).max(), 4)

    def test_inference_tokens_match_training_tokens(self):
        _, text = self.games[0]
        lines = [line for line in text.splitlines() if line.strip()]
        d = self.ext.process_game(text, 0, 0, 0, False)
        for i in range(0, len(d["action"]), 37):
            seat, ev = int(d["seat"][i]), int(d["event_idx"][i])
            toks = self.ext.tokens_for_events(lines[:ev + 1], seat)["tokens"]
            np.testing.assert_array_equal(toks, d["tokens"][i, :d["n_tokens"][i]])

    def test_dphi_telescopes_to_final_utility(self):
        """每个座位各局 ΔΦ 之和 = 真实终局效用 U − 东1局开始时的 Φ（v2 第 6 节势函数塑形的恒等式）。"""
        from mjvalue.data import LabelTable  # noqa: PLC0415

        d_dir = data_dir()
        labels = LabelTable(ROOT.parent / "grp" / "data" / "grp_v1.npz", d_dir / "labels_v1.npz", torch.device("cpu"))
        checked = 0
        for ref, text in self.games:
            raw = self.ext.process_game(text, ref, 0, 0, False)
            from mjvalue.data import _to_torch  # noqa: PLC0415

            b = labels.attach(_to_torch(raw))
            for seat in range(4):
                sel = b["seat"] == seat
                per_kyoku = {}
                for k, dphi in zip(b["kyoku"][sel].tolist(), b["dphi"][sel][:, 0].tolist()):
                    per_kyoku[k] = dphi
                n_rounds = int(b["n_kyoku"][sel][0])
                if len(per_kyoku) != n_rounds:
                    continue  # 某局这个座位没有决策点（极少见）
                start = int(labels.offsets[ref])
                expected = float(b["u_true"][sel][0]) - float(labels.phi[start, seat])
                self.assertAlmostEqual(sum(per_kyoku.values()), expected, places=4)
                checked += 1
        self.assertGreater(checked, 0)

    def test_attach_td_targets(self):
        """局终标签是下一局开始时的 GRP 分布；最后一局是真实排列；起点是本局开始时的 GRP。"""
        from mjvalue.data import LabelTable, _to_torch  # noqa: PLC0415

        d_dir = data_dir()
        if not (d_dir / "labels_v2.npz").exists():
            self.skipTest("没有 labels_v2.npz")
        labels = LabelTable(ROOT.parent / "grp" / "data" / "grp_v1.npz", d_dir / "labels_v1.npz", torch.device("cpu"))
        ref, text = self.games[0]
        raw = self.ext.process_game(text, ref, 0, 0, False, trajectory=True, kyoku_per_game=0, seats_per_kyoku=4)
        b = labels.attach_td(_to_torch(raw))
        torch.testing.assert_close(b["end_target"].sum(-1), torch.ones(len(b["perm"])))
        last = b["is_last_kyoku"]
        self.assertTrue(bool(last.any()) and bool((~last).any()))
        torch.testing.assert_close(b["end_target"][last], torch.nn.functional.one_hot(b["perm"][last], 24).float())
        # 下一局开始的 Φ（GRP 期望效用）= 局终标签的期望效用；本局开始同理
        u_end = b["end_target"] @ labels.perm_utility[:, 0]
        phi_next = b["phi_now"][:, 0] + b["dphi"][:, 0]
        torch.testing.assert_close(u_end[~last], phi_next[~last], atol=2e-3, rtol=0)
        u_start = torch.softmax(b["grp_start"], -1) @ labels.perm_utility[:, 0]
        torch.testing.assert_close(u_start, b["phi_now"][:, 0], atol=2e-3, rtol=0)
        self.assertEqual(tuple(b["glob"].shape), (len(b["perm"]), 10))

    def test_deal_in_label_matches_outcome(self):
        for _, text in self.games:
            d = self.ext.process_game(text, 0, 0, 0, False)
            hit = d["deal_in"] == 1
            self.assertTrue((d["outcome"][hit] == 1).all(), "放铳的弃牌所在局，结果类别必须是放铳")


@unittest.skipIf(not real_games(1), "没有预处理数据（data/ 或 VALUE_TEST_DATA）")
class TrajectoryTest(unittest.TestCase):
    """v2 轨迹模式与特权观测。"""

    @classmethod
    def setUpClass(cls):
        cls.ext = load_ext()
        cls.games = real_games(3)

    def test_full_trajectories_cover_all_decisions(self):
        """全部局、全部座位的轨迹 = 普通模式全部决策点去掉杠选牌二段决策，顺序一致。"""
        for _, text in self.games:
            full = self.ext.process_game(text, 0, 0, 0, False)
            traj = self.ext.process_game(text, 0, 0, 0, False, trajectory=True, kyoku_per_game=0, seats_per_kyoku=4)
            keep = full["kan_select"] == 0
            for key in ("seat", "kyoku", "event_idx", "action"):
                np.testing.assert_array_equal(traj[key], full[key][keep])
            self.assertTrue((traj["kan_select"] == 0).all())

    def test_trajectory_steps(self):
        _, text = self.games[0]
        for seed in range(5):
            d = self.ext.process_game(text, 3, 0, seed, False, trajectory=True, kyoku_per_game=2, seats_per_kyoku=1)
            pairs = sorted(set(zip(d["seat"].tolist(), d["kyoku"].tolist())))
            self.assertLessEqual(len(pairs), 2)
            self.assertEqual(len({k for _, k in pairs}), len(pairs), "每局只抽一个座位")
            for seat, kyoku in pairs:
                sel = (d["seat"] == seat) & (d["kyoku"] == kyoku)
                n = int(sel.sum())
                np.testing.assert_array_equal(d["step"][sel], np.arange(n))
                self.assertTrue((d["traj_len"][sel] == n).all())
                self.assertTrue((np.diff(d["event_idx"][sel]) > 0).all(), "轨迹按发生顺序")

    def test_oracle_rows_well_formed(self):
        _, text = self.games[0]
        d = self.ext.process_game(text, 0, 0, 0, False, with_oracle=True)
        o = d["oracle_f16_bits"].view(np.float16).astype(np.float32)
        self.assertEqual(o.shape[1:], (self.ext.ORACLE_ROWS, 34))
        for j in range(3):
            blk = o[:, 17 * j:17 * (j + 1)]
            hand = blk[:, 0:4]
            self.assertTrue((hand[:, 1:] <= hand[:, :-1]).all(), "第 r 张同种牌的行只有在前 r-1 行都为 1 时才为 1")
            tiles = hand.sum(axis=(1, 2))
            self.assertTrue(((tiles >= 1) & (tiles <= 14)).all())
            self.assertTrue((blk[:, 7:14, 0].sum(1) == 1).all(), "向听 one-hot 恰好一行")

    def test_belief_targets_from_real_oracle(self):
        """真实牌谱：对手手牌张数合理；有听牌就一定是 0 向听。"""
        from mjvalue.selfview import belief_targets  # noqa: PLC0415

        for _, text in self.games:
            d = self.ext.process_game(text, 0, 0, 0, False, with_oracle=True)
            t = belief_targets(torch.from_numpy(d["oracle_f16_bits"].view(np.float16)))
            tiles = t["count"].sum(-1)
            self.assertTrue(bool(((tiles >= 1) & (tiles <= 14)).all()))
            has_wait = t["wait"].sum(-1) > 0
            self.assertTrue(bool((t["tenpai"][has_wait] == 1).all()))
            self.assertTrue(0 < float(t["tenpai"].mean()) < 1)

    def test_oracle_matches_opponent_own_view(self):
        """同一事件上对手也有决策点时，我们编码的对手手牌（7 行）= 对手自己 Mortal 观测的前 7 行。"""
        compared = 0
        for _, text in self.games:
            d = self.ext.process_game(text, 0, 0, 0, True, with_oracle=True)
            obs = d["obs_f16_bits"].view(np.float16)
            o = d["oracle_f16_bits"].view(np.float16)
            where = {}
            for i in range(len(d["action"])):
                if not d["kan_select"][i]:
                    where[(int(d["seat"][i]), int(d["event_idx"][i]))] = i
            for (seat, ev), i in where.items():
                for j in range(3):
                    other = where.get(((seat + j + 1) % 4, ev))
                    if other is not None:
                        np.testing.assert_array_equal(o[i, 17 * j:17 * j + 7], obs[other, 0:7])
                        compared += 1
        self.assertGreater(compared, 10)

    def test_stream_keeps_trajectories_whole(self):
        from mjvalue.data import SplitIndex  # noqa: PLC0415

        index = SplitIndex(data_dir(), "train").subset(np.arange(40))
        stream = self.ext.Stream(str(index.blob), index.offsets.tolist(), index.lengths.tolist(), index.game_ref.tolist(),
                                 k_per_seat=0, batch_size=64, threads=2, seed=1, shuffle=True, loop_forever=False,
                                 with_obs=False, with_tokens=False, buffer_samples=512, with_oracle=True,
                                 trajectory=True, kyoku_per_game=1, seats_per_kyoku=1)
        seen = 0
        while (b := stream.next_batch()) is not None:
            self.assertGreaterEqual(len(b["traj"]), 1)
            self.assertIn("oracle_f16_bits", b)
            for t in np.unique(b["traj"]):
                sel = b["traj"] == t
                self.assertTrue((np.diff(np.flatnonzero(sel)) == 1).all(), "同一轨迹的样本在批内连续")
                np.testing.assert_array_equal(b["step"][sel], np.arange(int(sel.sum())))
                self.assertEqual(int(b["traj_len"][sel][0]), int(sel.sum()), "轨迹没有被拆到两个批次")
                self.assertEqual(len(set(b["game_ref"][sel].tolist())), 1)
            seen += len(np.unique(b["traj"]))
        self.assertEqual(seen, stream.stats()["games_ok"], "每场一条轨迹（1 局 × 1 座位）")


LIBRIICHI_DIR = Path(os.environ.get("LIBRIICHI_PY_DIR", str(ROOT.parents[1] / "train" / "mjselfplay")))


def _have_libriichi_ext() -> bool:
    return any(LIBRIICHI_DIR.glob("libriichi*.so")) or any(LIBRIICHI_DIR.glob("libriichi*.pyd"))


@unittest.skipIf(not (_have_libriichi_ext() and real_games(1)),
                 "需要已编译的 libriichi 扩展（LIBRIICHI_PY_DIR 或 train/mjselfplay）与预处理数据")
class MortalCrosscheckTest(unittest.TestCase):
    def test_identical_to_gameplay_loader(self):
        sys.path.insert(0, str(LIBRIICHI_DIR))
        from libriichi.dataset import GameplayLoader  # noqa: PLC0415

        ext = load_ext()
        loader = GameplayLoader(4, oracle=False)
        for _, text in real_games(3):
            d = ext.process_game(text, 0, 0, 0, True)
            obs = d["obs_f16_bits"].view(np.float16).astype(np.float32)
            for gp in loader.load_log(text):
                p = gp.take_player_id()
                sel = np.flatnonzero(d["seat"] == p)
                np.testing.assert_array_equal(d["action"][sel], np.asarray(gp.take_actions()))
                np.testing.assert_array_equal(d["mask"][sel].astype(bool), np.stack(gp.take_masks()))
                np.testing.assert_allclose(obs[sel], np.stack(gp.take_obs()), atol=2e-3)
                np.testing.assert_array_equal(d["kyoku"][sel], np.frombuffer(bytes(gp.take_at_kyoku()), dtype=np.uint8))

    def test_oracle_identical_to_gameplay_loader(self):
        """特权观测 = Mortal 训练用 GameplayLoader(oracle=True) 的 invisible_obs 前 51 行（之后的牌山等行不编码）。"""
        sys.path.insert(0, str(LIBRIICHI_DIR))
        from libriichi.dataset import GameplayLoader  # noqa: PLC0415

        ext = load_ext()
        loader = GameplayLoader(4, oracle=True)
        for _, text in real_games(3):
            d = ext.process_game(text, 0, 0, 0, False, with_oracle=True)
            o = d["oracle_f16_bits"].view(np.float16).astype(np.float32)
            for gp in loader.load_log(text):
                p = gp.take_player_id()
                sel = np.flatnonzero(d["seat"] == p)
                ref = np.stack(gp.take_invisible_obs())[:, :ext.ORACLE_ROWS]
                np.testing.assert_allclose(o[sel], ref, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
