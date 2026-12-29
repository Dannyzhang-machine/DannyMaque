"""Check the complete staged v4 tensor using real frozen branch positions."""
import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("libriichi", root / "mjselfplay/libriichi.so")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    from mjselfplay.gpu_sp import GpuSP
    data = torch.load(args.fixture, map_location="cpu", weights_only=False)
    buf, refs = [], []
    encoder = GpuSP(torch.device("cuda:0"), 64)
    count = staged = 0

    def verify():
        nonlocal count, staged
        staged += sum(x[-1, 0] == -1 for x in buf)
        device = torch.tensor(np.stack(buf), device="cuda", dtype=torch.bfloat16)
        truth = torch.tensor(np.stack(refs), device="cuda", dtype=torch.bfloat16)
        encoder(device)
        if not torch.equal(device, truth):
            bad = (device != truth).nonzero()[:12].tolist()
            raise ValueError(f"GPU v4 observation mismatch {bad}")
        count += len(buf)
        buf.clear()
        refs.clear()

    for game in sorted(data["logs"]):
        states = [native.state.PlayerState(i) for i in range(4)]
        for event in data["logs"][game][0].splitlines():
            if not event.strip():
                continue
            for s in states:
                cans = s.update(event)
                if not cans.can_act:
                    continue
                packed, mask = s._gpu_sp_staging(False)
                expected, original_mask = s.encode_obs(4, False)
                np.testing.assert_array_equal(mask, original_mask)
                buf.append(packed)
                refs.append(expected)
                if len(buf) == 64:
                    verify()
            if count >= 4096:
                break
        if count >= 4096:
            break
    if buf:
        verify()
    if staged == 0:
        raise ValueError("no GPU encoded rows exercised")
    print(f"{count} full observations bitwise equal after BF16 transfer, {staged} GPU staged", flush=True)


if __name__ == "__main__":
    main()
