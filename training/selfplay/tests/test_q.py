"""推演 Q（q_v1）的测试：目标与指标、模型初始化与损失、换手引擎、采集 → 训练 → 报告 → 对局的端到端（很小的随机模型）。

    python -m unittest tests.test_q
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_selfplay import GRP_MODEL, TINY_POLICY, _save_tiny_models, have_libriichi  # noqa: E402

from mjselfplay import import_deps  # noqa: E402
from mjselfplay.qmodel import diff_metrics, init_from_policy, pick_gain, q_loss, targets  # noqa: E402

import_deps()
from mjpolicy.model import PolicyConfig, PolicyModel  # noqa: E402


class TargetsTest(unittest.TestCase):
    def test_targets_and_paired_noise(self):
        rng = np.random.default_rng(0)
        P, C, K = 400, 3, 8
        true = rng.normal(size=(P, C)) * 0.05
        shared = rng.normal(size=(P, 1, K)) * 0.2  # 公共随机数：各候选共有的噪声
        u = true[:, :, None] + shared + rng.normal(size=(P, C, K)) * 0.02
        cand = np.tile(np.arange(C), (P, 1))
        cand[:50, 2] = -1
        u[60, 1, 3] = np.nan  # 一次失败：丢掉这个候选
        y, valid, se2 = targets(u.astype(np.float32), cand)
        self.assertFalse(valid[:50, 2].any())
        self.assertFalse(valid[60, 1])
        # 共有噪声在候选差里抵消：差的标准误只剩独立部分（0.02² / K 量级，乘上中心化的系数 (C−1)/C）
        self.assertLess(float(np.nanmean(se2[valid])), 3 * 0.02 ** 2 / K)
        m = diff_metrics(true.astype(np.float32), y, valid, se2)
        self.assertGreater(m["corr"], 0.95)
        self.assertGreater(m["reliability"], 0.9)
        self.assertAlmostEqual(m["slope"], 1.0, delta=0.1)

    def test_pick_gain(self):
        y = np.array([[0.0, 0.1, -0.1], [0.0, -0.2, 0.0], [0.0, 0.05, 0.0]], np.float32)
        valid = np.ones((3, 3), bool)
        pred = np.array([[0.0, 0.2, 0.0], [0.0, 0.1, 0.0], [0.0, 0.001, 0.0]], np.float32)
        g0 = pick_gain(pred, y, valid, 0.0)
        self.assertAlmostEqual(g0["switch_rate"], 1.0)
        self.assertAlmostEqual(g0["gain_mean"], (0.1 - 0.2 + 0.05) / 3, places=6)
        g1 = pick_gain(pred, y, valid, 0.05)  # 第 3 行的差 0.001 不到 τ：不换
        self.assertAlmostEqual(g1["switch_rate"], 2 / 3)
        self.assertAlmostEqual(g1["gain_mean"], (0.1 - 0.2) / 3, places=6)


class QModelTest(unittest.TestCase):
    def _policy_ckpt(self, d: Path) -> Path:
        torch.manual_seed(0)
        pol = PolicyModel(PolicyConfig(**TINY_POLICY))
        path = d / "pol.pt"
        torch.save({"model": pol.state_dict(), "config": pol.cfg.to_dict(), "kind": "policy_bc"}, path)
        return path

    def test_init_and_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = init_from_policy(self._policy_ckpt(Path(tmp)), dropout=0.0)
        B = 64
        obs = torch.randn(B, 1012, 34)
        mask = torch.ones(B, 46, dtype=torch.bool)
        ks = torch.zeros(B, dtype=torch.bool)
        q = model.q(obs, mask, ks)
        self.assertEqual(tuple(q.shape), (B, 46))
        self.assertLess(float(q.abs().max()), 1e-6)  # 打分头最后一层与价值头置零：开始时 Q = 0
        cand = torch.tensor([[3, 7, -1]] * B)
        y = torch.stack([obs[:, 0, 3].tanh() * 0.05, -obs[:, 0, 3].tanh() * 0.05, torch.zeros(B)], 1)
        b = {"cand": cand, "valid": cand >= 0, "y": y}
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        first = None
        for _ in range(60):
            loss, _ = q_loss(model.q(obs, mask, ks), b, 0.1)
            first = first if first is not None else float(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(float(loss), 0.5 * first)

    def test_rerank_engine_rule(self):
        from mjselfplay.engines import QRerankEngine  # noqa: PLC0415

        class Pol(torch.nn.Module):
            cfg = PolicyConfig(**TINY_POLICY)

            def forward(self, obs, mask, ks):
                lg = torch.full((obs.shape[0], 46), -1e9)
                lg[:, 5], lg[:, 6], lg[:, 7] = 2.0, 1.0, -3.0  # 首选 5（0.71）、次选 6（0.26）、7（0.013 < p_min）
                lg[1, 6] = -5.0  # 第 2 行首选确定：不换
                return lg

        class Q(torch.nn.Module):
            def q(self, obs, mask, ks):
                q = torch.zeros(obs.shape[0], 46)
                q[:, 6] = 0.01
                q[:, 7] = 0.5  # 7 的概率不到 p_min，不是候选
                q[2, 6] = 0.001  # 第 3 行 Q 的差不到 τ
                return q

        eng = QRerankEngine(Pol(), Q(), torch.device("cpu"), tau=0.005)
        obs = torch.zeros(3, 1012, 34)
        out = eng._logits(obs, torch.ones(3, 46, dtype=torch.bool))
        self.assertEqual(out.argmax(-1).tolist(), [6, 5, 5])


@unittest.skipIf(not (have_libriichi() and GRP_MODEL.exists()), "需要 libriichi 与冻结 GRP")
class QEndToEndTest(unittest.TestCase):
    def test_collect_train_report_play(self):
        from mjselfplay import qdata, qmodel  # noqa: PLC0415
        from mjselfplay.evaluate import duplicate_eval, make_engine  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _save_tiny_models(tmp)
            # 打分头最后一层随机化：零初始化时合法动作等概率，没有"首选确定"的局面，对照局面就抽不到
            ck = torch.load(tmp / "pi0.pt", weights_only=False)
            torch.manual_seed(1)
            ck["model"]["head.4.weight"] = torch.randn_like(ck["model"]["head.4.weight"]) * 3.0
            ck["model"]["act_emb.weight"] = torch.randn_like(ck["model"]["act_emb.weight"])  # 各动作的 logit 拉开
            torch.save(ck, tmp / "pi0.pt")
            cfg = {
                "models": {"policy": str(tmp / "pi0.pt"), "grp": str(GRP_MODEL), "vg": str(tmp / "vg.pt"),
                           "vh": str(tmp / "vh.pt")},
                "league": {"opponents": [{"name": "pi0", "kind": "policy", "path": str(tmp / "pi0.pt"), "weight": 1.0,
                                          "temperature": 1.0, "epsilon": 0.05}],
                           "self_weight": 1.0, "self_epsilon": 0.05},
                "collect": {"seeds_per_round": 2, "opponents_per_round": 2, "play_threads": 2, "play_devices": "",
                            "test_k": 4},
                "branch": {"k": 2, "budget_jobs": 200, "max_seconds": 60, "threads_per_device": 2, "jobs_per_call": 64,
                           "p_min": 0.02},
            }
            (tmp / "q.json").write_text(json.dumps(cfg), encoding="utf-8")
            qdata.main(["--config", str(tmp / "q.json"), "--out", str(tmp / "train"), "--rounds", "3", "--device", "cpu"])
            qdata.main(["--config", str(tmp / "q.json"), "--out", str(tmp / "test"), "--rounds", "2", "--test",
                        "--device", "cpu"])
            qdata.main(["--config", str(tmp / "q.json"), "--out", str(tmp / "distill"), "--rounds", "2",
                        "--labels-only", "--device", "cpu"])
            with np.load(tmp / "distill" / "chunk_00000.npz") as z:
                self.assertNotIn("u", z.files)
                self.assertEqual((~z["control"]).sum(), z["n_uncertain"])
                self.assertTrue(np.isfinite(z["u_qg"][z["cand"] >= 0]).all())
                self.assertTrue(np.isfinite(z["u_qh"][z["cand"] >= 0]).all())
            chunks = sorted((tmp / "train").glob("chunk_*.npz"))
            self.assertEqual(len(chunks), 3)
            with np.load(chunks[0]) as z:
                self.assertEqual(z["obs"].dtype, np.float16)
                self.assertEqual(z["u"].shape[2], 2)
                self.assertEqual(len(z["obs"]), len(z["cand"]))
                self.assertTrue(np.isfinite(z["u"]).any())
                self.assertTrue(z["control"].any())  # 首选确定的对照局面
            with np.load(sorted((tmp / "test").glob("chunk_*.npz"))[0]) as z:
                self.assertEqual(z["u"].shape[2], 4)
                self.assertIn("u_qg", z.files)
                self.assertFalse(z["control"].any())
            # 续跑：已有的块不动，从下一轮接着采
            qdata.main(["--config", str(tmp / "q.json"), "--out", str(tmp / "train"), "--rounds", "1", "--device", "cpu"])
            self.assertTrue((tmp / "train" / "chunk_00003.npz").exists())
            qmodel.main(["train", "--data", str(tmp / "train"), "--init", str(tmp / "pi0.pt"), "--out", str(tmp / "q"),
                         "--hours", "0.003", "--batch", "32", "--eval-every", "5", "--valid-every", "2", "--warmup", "2",
                         "--device", "cpu"])
            self.assertTrue((tmp / "q" / "q_best.pt").exists())
            qmodel.main(["train", "--data", str(tmp / "distill"), "--init", str(tmp / "pi0.pt"),
                         "--out", str(tmp / "distilled_q"), "--target", "u_qg", "--hours", "0.001",
                         "--batch", "32", "--eval-every", "5", "--valid-every", "2", "--warmup", "2",
                         "--device", "cpu"])
            distilled = torch.load(tmp / "distilled_q" / "q_best.pt", weights_only=False)
            self.assertEqual(set(distilled["valid"]["candidate_diff_r2"]),
                             {"distilled_q", "vh_q", "rl_v1_logp_linear"})
            qmodel.main(["eval", "--q", str(tmp / "q" / "q_best.pt"), "--data", str(tmp / "test"),
                         "--out", str(tmp / "report.md"), "--device", "cpu"])
            rep = json.loads((tmp / "report.json").read_text(encoding="utf-8"))
            self.assertIn("V_g 的 Q 头", rep["baselines"])
            self.assertEqual(rep["split_unit"], "chunk")
            self.assertEqual(rep["selection_positions"] + rep["held_out_positions"], rep["uncertain_positions"])
            self.assertEqual(rep["held_out_pick"]["tau"], rep["chosen_tau"])
            self.assertEqual(rep["vg_reference"]["tau"], 0)
            self.assertGreater(rep["uncertain_per_hanchan"], 0)
            spec = f"qrerank:{tmp / 'pi0.pt'}::{tmp / 'q' / 'q_best.pt'}::{rep['chosen_tau']}"
            ch = make_engine(spec, torch.device("cpu"), "ch")
            op = make_engine(f"policy:{tmp / 'pi0.pt'}", torch.device("cpu"), "op")
            r = duplicate_eval(ch, op, seed_start=7, n_seeds=1, block=1, log_root=tmp)
            self.assertEqual(r["games"], 4)


if __name__ == "__main__":
    unittest.main()
