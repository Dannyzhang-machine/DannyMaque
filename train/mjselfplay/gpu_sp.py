"""Expand high-shanten staging rows on the inference stream before the policy reads them."""
import ctypes
from functools import lru_cache
import gzip
import os
from pathlib import Path

import numpy as np
import torch


def resolve_library() -> Path | None:
    spec = os.environ.get("MJ_GPU_SP_LIBRARY", "").strip()
    if not spec or spec == "0":
        return None
    p = Path(__file__).with_name("libgpu_sp.so") if spec in ("1", "auto") else Path(spec)
    return p if p.is_file() else None


@lru_cache(maxsize=None)
def resources(device):
    lib_path = resolve_library()
    if lib_path is None:
        raise FileNotFoundError(f"GPU SP library not found: {os.environ.get('MJ_GPU_SP_LIBRARY')}")
    launch = ctypes.CDLL(str(lib_path)).encode_sp
    ptr = ctypes.c_void_p
    launch.argtypes = [ptr, ctypes.c_int, ptr, ptr, ptr, ptr]
    launch.restype = ctypes.c_int
    repo = Path(__file__).resolve().parents[2]
    data = Path(os.environ.get("LIBRIICHI_DIR", str(repo / "external" / "libriichi"))) / "src" / "algo" / "data"
    tables = []
    for suit in ("suhai", "jihai"):
        packed = np.frombuffer(gzip.decompress((data/f"shanten_{suit}.bin.gz").read_bytes()), np.uint8)
        expanded = np.stack((packed & 15, packed >> 4), axis=1)
        tables.append(torch.from_numpy(expanded).to(device))
    return launch, tables


class GpuSP:
    def __init__(self, device, capacity):
        self.launch, self.tables = resources(device)
        self.ranks = torch.empty((capacity, 34), dtype=torch.int32, device=device)

    def __call__(self, obs):
        if obs.dtype != torch.bfloat16 or not obs.is_contiguous():
            raise ValueError("GPU SP requires contiguous BF16 observations")
        err = self.launch(obs.data_ptr(), obs.shape[0], self.ranks.data_ptr(),
                          *(t.data_ptr() for t in self.tables), torch.cuda.current_stream(obs.device).cuda_stream)
        if err:
            raise RuntimeError(f"GPU SP kernel launch failed with CUDA error {err}")
