"""Check the seven released checkpoints on CPU using synthetic inputs.

Run after download_models.py. No raw replays or Rust extensions are needed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

from download_models import DEFAULT_MANIFEST, REPO_ROOT, load_manifest, verify_entry

sys.path[:0] = [str(REPO_ROOT / "utils" / d) for d in ("grp", "policy", "value", "vh_v3")]
from mjgrp.model import GRPConfig, GRPModel
from mjpolicy.model import PolicyConfig, PolicyModel
from net import Net


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT, help="Same root used for download_models.py")
    args = parser.parse_args()
    torch.set_num_threads(2)
    obs = torch.zeros(1, 1012, 34)
    mask = torch.zeros(1, 46, dtype=torch.bool)
    mask[0, :5] = True
    entries = load_manifest(DEFAULT_MANIFEST)["files"]
    for entry in entries:
        ok, reason = verify_entry(entry, args.output_dir)
        if not ok:
            raise SystemExit(reason)
        file = args.output_dir / entry["local_path"]
        state = torch.load(file, map_location="cpu", weights_only=True)
        if entry["id"] == "grp_v1":
            model = GRPModel(GRPConfig(**state["config"]))
            model.load_state_dict(state["model"])
            logits = model.eval()(torch.tensor([[[0, 0, 0, 250, 250, 250, 250]]]), torch.tensor([0]))
            prob = model.calibrated_log_probs(logits).exp().reshape(1, 24)
        elif entry["id"] == "vh_v3":
            model = Net(state["blocks"])
            model.load_state_dict(state["model"])
            out = model.eval()(obs, torch.zeros(1, 10), torch.full((1, 24), 1 / 24).log())
            if out["ron"].shape != (1, 3, 34) or not all(t.isfinite().all() for t in out.values()):
                raise ValueError(f"Invalid situation outputs in {file.name}")
            prob = out["v"].exp()
        else:
            model = PolicyModel(PolicyConfig(**state["config"]))
            model.load_state_dict(state["model"])
            logits = model.eval()(obs, mask, torch.tensor([False]))
            prob = model.log_probs(logits).exp()
            if prob.shape != (1, 46) or prob[~mask].count_nonzero():
                raise ValueError(f"Invalid action mask in {file.name}")
        torch.testing.assert_close(prob.sum(-1), torch.ones(1))
        print(f"{file.name}: SHA-256, parameters and CPU forward pass OK")


if __name__ == "__main__":
    main()
