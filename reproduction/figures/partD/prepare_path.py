"""48 个新快照在针里的位置：自己的平均名次，三家相对座位的残差（扣掉对手自身强弱，口径同 j_cage.py）。→ path.npz"""
import sys, numpy as np; from pathlib import Path
X = Path(__file__).resolve().parents[3] / "explanation"; sys.path.insert(0, str(X / "v14_elo/lines")); import schedule as S
s = np.load(X / "v14_elo/analysis/cage_models.npz")["s"]; z = np.load(X / "runs/d_elo_lines_20261224/games.npz"); q = z["seats"][::4].astype(int); r = z["rank"].reshape(-1, 4, 4); m = np.stack([np.stack([r[:, k, (p - k) % 4] for k in range(4)], 1).mean(1) for p in range(4)], 1) + 1.
o = m[:, 1:] - 4 / 3 * s[q[:, 1:]]; o -= o.mean(1, keepdims=True); own = 2.5 + (m[:, 0] - 2.5 + s[q[:, 1:]].mean(1)) * 39 / 38; F = q[:, 0]
I = np.arange(39, 87); O = np.array([o[F == i].mean(0) for i in I]); SE = np.array([o[F == i].std(0) / (F == i).sum() ** .5 for i in I]); W = np.array([own[F == i].mean() for i in I]); np.savez(Path(__file__).parent / "path.npz", own=W, opp=O, se=SE); print("横向误差", SE.mean().round(4), "最大偏离", abs(O).max().round(4), "名次", W.min().round(3), W.max().round(3))
