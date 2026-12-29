"""场况模型训练参数里与设备相关的默认值。批量、线程、缓冲区由 train_vg / train_sv 的 resolve_auto 决定。"""

from __future__ import annotations

import torch

from . import import_mjgrp

import_mjgrp()
from mjgrp.autotune import is_auto  # noqa: E402

BYTES_PER_BUFFERED_SAMPLE = 72 * 1024  # 混合缓冲区里每个样本约 72 KB


def choose_precision(tcfg: dict, device: torch.device) -> str:
    if not is_auto(tcfg["precision"]):
        return tcfg["precision"]
    return "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
