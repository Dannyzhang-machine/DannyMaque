"""Check labels and branch returns in the patched checkout using one real game."""
import sys
from pathlib import Path

import numpy as np
import torch

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "training/selfplay_v2_20261119"))
from mjselfplay.labels import LabelTable, grp_log_probs, load_grp
from mjeval.rollout import Valuer
from mjgrp.model import PT_SCALE, UTILITY_BY_RANK, complete_pt, score_component

weights = Path(sys.argv[2]).resolve()
with np.load(root / "training/grp/data/grp_v1.npz") as data:
    game = int(np.flatnonzero((data["platform"] == 1) & (np.diff(data["offsets"]) >= 2))[0])
    start, end = data["offsets"][game:game + 2]
    boundaries = data["boundaries"][start:end]
    rank, scores = data["rank"][game], data["final_scores"][game]

device = torch.device("cpu")
grp = load_grp(weights, device)
lp, score = grp_log_probs(grp, [boundaries], device, with_score=True)[0]
table = LabelTable.from_games([boundaries], rank[None], scores[None], [lp], device, score_predictions=[score])
K = len(boundaries)
out = table.attach_td(dict(game_ref=torch.zeros(K*4, dtype=torch.long),
    kyoku=torch.arange(K).repeat_interleave(4), seat=torch.arange(4).repeat(K),
    n_kyoku=torch.full((K*4,), K)))
truth = torch.tensor([complete_pt(r, p) / PT_SCALE for r, p in zip(rank, scores)], dtype=torch.float32)
torch.testing.assert_close(out["u_end"][-4:], truth)
torch.testing.assert_close(out["dphi"][:, 0].view(K, 4).sum(0), truth - table.phi[0])
torch.testing.assert_close(out["u_end"][:4], (torch.tensor(lp[1]).exp() @ table.perm_utility + torch.tensor(score[1])))
assert [score_component(p) for p in (23900, 24000, 24900, 25000, 25100)] == [-1, -1, 0, 0, 1]
valuer = Valuer(str(weights), UTILITY_BY_RANK, device)
# Bankruptcy forces the normal terminal path, including the remaining riichi stick.
final = [45200, 28800, 26100, -1100]
result = (None, final, 1, True, False, False, None)
u = valuer.values([(boundaries, 0, s, result) for s in range(4)])
np.testing.assert_allclose(u * PT_SCALE, [157, 69, -3, -281])
print("Full terminal settlement, next-boundary bootstrap, seat rotation and telescoping passed.")
