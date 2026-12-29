"""GRP 推理接口：给后续 π₀ / V_full / 奖励塑形计算顺位势函数 Φ。

    from mjgrp.predict import GRPPredictor
    grp = GRPPredictor.load("models/grp/grp.pt", device="cpu")
    out = grp.predict_events(mjai_events, platform="majsoul")
    out["rank_probs"][-1]        # 最近一局开始时，四家 [4 座位, 4 名次] 概率
    out["expected_utility"][-1]  # 四家期望顺位效用 Φ，范围 [-1, 1]

奖励塑形（v2 第 6 节）：非终局 r'_t = Φ(x_{t+1}) - Φ(x_t)；终局一局用真实效用 U 代替 Φ(x_{t+1})，
整场之和为 U - Φ(x_0)。不要只累加预测变化而漏掉最后的真实结算。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .extract import boundaries_from_events
from .model import PERMUTATIONS, GRPConfig, GRPModel

PLATFORM_CODES = {"tenhou": 0, "majsoul": 1}


class GRPPredictor:
    def __init__(self, model: GRPModel, device):
        self.model = model.eval()
        self.device = torch.device(device)

    @classmethod
    def load(cls, path: str | Path, device="cpu") -> "GRPPredictor":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = GRPModel(GRPConfig(**ckpt["config"])).to(device)
        model.load_state_dict(ckpt["model"])  # 含校准温度 buffer
        return cls(model, device)

    @torch.no_grad()
    def predict_boundaries(self, boundaries: np.ndarray, platform: str | int = "majsoul") -> dict:
        """boundaries: [R, 7] 原始边界（点数单位 100）。返回每个边界位置的预测。"""
        code = PLATFORM_CODES[platform] if isinstance(platform, str) else int(platform)
        x = torch.as_tensor(np.asarray(boundaries, dtype=np.int16), device=self.device)[None]
        log_probs = self.model.calibrated_log_probs(self.model(x, torch.tensor([code], device=self.device)))[0]
        return {
            "perm_probs": log_probs.exp().cpu().numpy(),  # [R, 24]，排列顺序见 PERMUTATIONS
            "rank_probs": self.model.rank_probs(log_probs).cpu().numpy(),  # [R, 4, 4]
            "expected_utility": self.model.expected_utility(log_probs).cpu().numpy(),  # [R, 4]
        }

    def predict_events(self, events, platform: str | int = "majsoul") -> dict:
        boundaries = boundaries_from_events(events)
        if len(boundaries) == 0:
            raise ValueError("事件中还没有 start_kyoku")
        return self.predict_boundaries(boundaries, platform)


__all__ = ["GRPPredictor", "PERMUTATIONS"]
