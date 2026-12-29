"""π₀ 行为克隆：决策类型、加权损失、老师优势的形状与约束。"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mjpolicy.bc import DECISION_TYPES, AdvantageScale, BCMetrics, bc_weighted_loss, decision_type  # noqa: E402
from mjpolicy.model import A_AGARI, A_PASS, A_PON, A_RIICHI  # noqa: E402


def masks():
    m = torch.zeros(5, 46, dtype=torch.bool)
    m[0, :5] = True                      # 普通弃牌
    m[1, :5] = True; m[1, A_RIICHI] = True  # noqa: E702 能立直
    m[2, A_PON] = True; m[2, A_PASS] = True  # noqa: E702 能碰
    m[3, A_AGARI] = True; m[3, A_PASS] = True  # noqa: E702 能荣和
    m[4, 3] = True                       # 只有一个合法动作
    return m


class BCTest(unittest.TestCase):
    def test_decision_type(self):
        t = decision_type(masks(), torch.tensor([0, 0, 0, 0, 1]))
        self.assertEqual([DECISION_TYPES[i] for i in t.tolist()], ["discard", "riichi", "call", "agari", "kan_select"])

    def test_weighted_loss(self):
        m = masks()
        b = {"mask": m, "action": torch.tensor([1, A_RIICHI, A_PASS, A_AGARI, 3])}
        logits = torch.randn(5, 46).masked_fill(~m, -1e9)
        plain, s = bc_weighted_loss(logits, b, label_smoothing=0.0)
        self.assertEqual(int(s[3]), 4)  # 单一合法动作的样本不计
        same, _ = bc_weighted_loss(logits, b, label_smoothing=0.0, adv=torch.zeros(5), beta=0.01)
        torch.testing.assert_close(plain, same)  # A 全为 0 时权重相同，等于普通 BC
        # 一个样本 A 很大：加权损失趋近于只看这个样本
        adv = torch.tensor([1.0, -1.0, -1.0, -1.0, 0.0])
        w, _ = bc_weighted_loss(logits, b, label_smoothing=0.0, adv=adv, beta=0.01, w_max=1e6)
        nll0 = -torch.log_softmax(logits, -1)[0, 1]
        torch.testing.assert_close(w, nll0, rtol=1e-3, atol=1e-3)

    def test_scale_and_metrics(self):
        sc = AdvantageScale("auto", 2.0)
        beta = sc.update(torch.tensor([0.1, -0.1, 0.0, 0.0]), torch.ones(4, dtype=torch.bool))
        self.assertGreater(beta, 0.0)
        m = masks()
        b = {"mask": m, "action": torch.tensor([1, A_RIICHI, A_PASS, A_AGARI, 3]), "kan_select": torch.zeros(5, dtype=torch.long)}
        adv_all = torch.zeros(5, 46)
        adv_all[0, 0] = -0.2  # 弃 0 号牌是大失误
        met = BCMetrics("cpu", 0.05)
        logits = torch.zeros(5, 46).masked_fill(~m, -1e9)
        logits[0, 0] = 10.0  # 策略几乎必然选 0 号牌
        met.update(logits, b, {"adv_all": adv_all, "adv": adv_all.gather(1, b["action"][:, None]).squeeze(1)})
        r = met.result()
        self.assertEqual(r["samples"], 4)
        self.assertAlmostEqual(r["by_type"]["discard"]["greedy_blunder"], 1.0)
        self.assertAlmostEqual(r["by_type"]["discard"]["human_blunder"], 0.0)


if __name__ == "__main__":
    unittest.main()
