"""Multi-device forwards that keep the original checkpoint and optimizer owners."""
from __future__ import annotations

import torch


class _Forward(torch.nn.Module):
    def __init__(self, model, dtype, encode):
        super().__init__()
        self.model = model
        self.dtype = dtype
        self.encode = encode

    def forward(self, *inputs):
        # Autocast precision is thread local. Select it inside every replica.
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype is not None):
            if self.encode:
                obs, glob = inputs
                return self.model.encode(obs, glob=glob)
            return self.model(*inputs)


def parallel_forward(model, devices, dtype, *, encode=False):
    return torch.nn.DataParallel(_Forward(model, dtype, encode), device_ids=devices)


def variant_devices(n_gpu, variants):
    """Partition visible GPU indices between the simultaneous BC variants."""
    if n_gpu < 1 or variants < 1:
        raise ValueError("At least one GPU and one variant are required")
    return [list(range(i, n_gpu, variants)) or [i % n_gpu] for i in range(variants)]
