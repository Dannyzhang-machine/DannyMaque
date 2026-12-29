"""把 preprocess 产出的 npz 整个装进设备内存，按半庄随机取批。

全量约 90 万场、1000 万个边界，int16 存放约 140 MB，直接放显存；
取批只是一次 gather，没有 DataLoader 进程、没有 CPU→GPU 拷贝瓶颈。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import DATA_SCHEMA_VERSION
from .model import ranks_to_perm_index
from .preprocess import SPLITS


class GRPData:
    def __init__(self, path: str | Path, device: torch.device | str = "cpu"):
        path = Path(path)
        with np.load(path) as npz:
            version = int(npz["schema_version"])
            if version != DATA_SCHEMA_VERSION:
                raise ValueError(f"数据 schema {version} 与代码 {DATA_SCHEMA_VERSION} 不一致，请重新预处理")
            arrays = {key: npz[key] for key in npz.files}
        manifest_path = path.with_suffix(".manifest.json")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        self.path = path
        self.device = torch.device(device)
        self.boundaries = torch.from_numpy(arrays["boundaries"].astype(np.int16)).to(self.device)
        offsets = torch.from_numpy(arrays["offsets"].astype(np.int64))
        self.offsets = offsets[:-1].to(self.device)
        self.lengths = (offsets[1:] - offsets[:-1]).to(self.device)
        self.platform = torch.from_numpy(arrays["platform"].astype(np.int64)).to(self.device)
        self.rank = torch.from_numpy(arrays["rank"].astype(np.int64)).to(self.device)
        if "final_scores" in arrays:
            self.final_scores = torch.from_numpy(arrays["final_scores"].astype(np.int32)).to(self.device)
            self.final_score_10k = (self.final_scores.float() - 25000.0) / 10000.0
        else:
            self.final_scores = None
            self.final_score_10k = None
        self.target = ranks_to_perm_index(self.rank)
        self.split = torch.from_numpy(arrays["split"].astype(np.int64)).to(self.device)
        self.date = arrays["date"]
        self.num_games = int(self.lengths.numel())

    def file_sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def indices(self, split: str) -> torch.Tensor:
        return torch.nonzero(self.split == SPLITS[split]).squeeze(1)

    def max_length(self) -> int:
        return int(self.lengths.max())

    def batch(self, game_idx: torch.Tensor):
        """返回 x [B, T, 7]、platform [B]、target [B]、lengths [B]。T 为本批最长局数。

        填充位置复制该半庄最后一个边界；它们位于有效位置之后，因果注意力不会让有效位置看到它们，
        损失与指标也按 lengths 屏蔽。
        """
        game_idx = game_idx.to(self.device)
        lengths = self.lengths[game_idx]
        T = int(lengths.max())
        pos = torch.arange(T, device=self.device)[None, :]
        pos = torch.minimum(pos, (lengths - 1)[:, None])
        x = self.boundaries[self.offsets[game_idx][:, None] + pos]
        return x, self.platform[game_idx], self.target[game_idx], lengths
