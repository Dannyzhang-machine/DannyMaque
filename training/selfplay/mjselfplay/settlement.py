"""Multi-settlement utility representation, normalization, sampling, and table scheduling (rl_v6).

Canonical 5-dim settlement vector:
    w = (w1, w2, w3, w4, w_score)
where final points are normalized as:
    score_norm = (final_points - 25000.0) / 10000.0   (1.0 = +10,000 pts)

Every settlement vector passed into PolicyModel / ValueModel / advantage computation is
normalized via `normalize_settlement(w)`:
  1. Center rank weights w[:4] to zero mean (rank utilities are invariant to additive shift).
  2. Divide all 5 entries by sqrt(mean(w[:4]^2) + (1.5 * w[4])^2) + 1e-8 so every rule has
     matched O(1) utility scale and policy-gradient magnitude.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch

from . import import_deps

import_deps()
from mjgrp.model import PERMUTATIONS  # noqa: E402

SETTLEMENT_DIM = 5
TABLE_SETTLEMENT_DIM = 20  # 4 relative seats x 5
SCORE_CENTER = 25000.0
SCORE_SCALE = 10000.0
SCORE_NORM_WEIGHT = 1.5
NORM_EPS = 1e-8

# Precomputed [24, 4, 4] one-hot table: _PERM_RANK_ONEHOT[perm_idx, seat, rank] == 1.0
_PERM_ARR = np.asarray(PERMUTATIONS, dtype=np.int64)  # [24, 4]
_PERM_RANK_ONEHOT_NP = np.zeros((24, 4, 4), dtype=np.float32)
for _k in range(24):
    for _s in range(4):
        _PERM_RANK_ONEHOT_NP[_k, _s, _PERM_ARR[_k, _s]] = 1.0
_PERM_RANK_ONEHOT_TORCH = torch.from_numpy(_PERM_RANK_ONEHOT_NP)


def score_to_norm(points):
    """Convert raw Tenhou/M-League points (25000 start) to canonical 10k-pt units."""
    return (points - SCORE_CENTER) / SCORE_SCALE


def normalize_settlement(w):
    """Center w[..., :4] to zero-mean and scale all 5 entries to matched O(1) utility scale.

    Supports both numpy/sequence inputs (returns float32 np.ndarray) and torch.Tensor inputs
    (returns float32 torch.Tensor on the same device).
    """
    if torch.is_tensor(w):
        x = w.to(dtype=torch.float32).clone()
        if x.shape[-1] != SETTLEMENT_DIM:
            raise ValueError(f"Expected last dim {SETTLEMENT_DIM}, got {tuple(x.shape)}")
        r = x[..., :4] - x[..., :4].mean(dim=-1, keepdim=True)
        s = x[..., 4:5]
        denom = torch.sqrt((r * r).mean(dim=-1, keepdim=True) + (SCORE_NORM_WEIGHT * s) ** 2) + NORM_EPS
        return torch.cat([r, s], dim=-1) / denom

    arr = np.asarray(w, dtype=np.float32)
    if arr.shape[-1] != SETTLEMENT_DIM:
        raise ValueError(f"Expected last dim {SETTLEMENT_DIM}, got {arr.shape}")
    r = arr[..., :4] - arr[..., :4].mean(axis=-1, keepdims=True)
    s = arr[..., 4:5]
    denom = np.sqrt(np.mean(r * r, axis=-1, keepdims=True) + (SCORE_NORM_WEIGHT * s) ** 2) + NORM_EPS
    return (np.concatenate([r, s], axis=-1) / denom).astype(np.float32)


# Raw (unnormalized) canonical presets in 10k-pt score units.
RAW_PRESETS: dict[str, np.ndarray] = {
    "SYM_RANK": np.array([1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0, 0.0], dtype=np.float32),
    "SAINT3": np.array([135.0, 65.0, -5.0, -255.0, 10.0], dtype=np.float32) / 255.0,
    "TOP_HEAVY": np.array([2.0, 0.0, -0.5, -1.5, 0.0], dtype=np.float32),
    "AVOID_4TH": np.array([0.6, 0.4, 0.2, -1.2, 0.0], dtype=np.float32),
    "M_LEAGUE": np.array([50.0, 10.0, -10.0, -30.0, 10.0], dtype=np.float32),
    "SCORE_HEAVY": np.array([0.3, 0.1, -0.1, -0.3, 1.0], dtype=np.float32),
}

PRESETS: dict[str, np.ndarray] = {name: normalize_settlement(vec) for name, vec in RAW_PRESETS.items()}

SYM_RANK = PRESETS["SYM_RANK"]
SAINT3 = PRESETS["SAINT3"]
TOP_HEAVY = PRESETS["TOP_HEAVY"]
AVOID_4TH = PRESETS["AVOID_4TH"]
M_LEAGUE = PRESETS["M_LEAGUE"]
SCORE_HEAVY = PRESETS["SCORE_HEAVY"]

# Explicit anchor sampling distribution so core evaluation rules are densely covered.
_ANCHOR_NAMES = ("SYM_RANK", "SAINT3", "M_LEAGUE", "TOP_HEAVY", "AVOID_4TH", "SCORE_HEAVY")
_ANCHOR_PROBS = np.array([0.30, 0.25, 0.20, 0.10, 0.10, 0.05], dtype=np.float64)


def get_preset(name: str, *, normalized: bool = True) -> np.ndarray:
    key = name.upper()
    table = PRESETS if normalized else RAW_PRESETS
    if key not in table:
        raise KeyError(f"Unknown settlement preset {name!r}; expected one of {sorted(table)}")
    return table[key].copy()


def _rand_float(rng) -> float:
    return float(rng.random())


def _rand_choice(rng, seq, probs=None):
    if isinstance(rng, np.random.Generator):
        idx = int(rng.choice(len(seq), p=probs))
        return seq[idx]
    if probs is None:
        return rng.choice(seq)
    return rng.choices(seq, weights=probs, k=1)[0]


def _rand_dirichlet3(rng, alpha: float = 0.7) -> np.ndarray:
    if isinstance(rng, np.random.Generator):
        return rng.dirichlet([alpha, alpha, alpha]).astype(np.float64)
    g = np.array([rng.gammavariate(alpha, 1.0) for _ in range(3)], dtype=np.float64)
    return g / max(float(g.sum()), 1e-12)


def sample_settlement(rng) -> np.ndarray:
    """Sample a normalized 5-dim monotone settlement vector w = (w1, w2, w3, w4, w_score).

    Distribution mix:
      - 45% explicit anchor presets (SYM_RANK, SAINT3, M_LEAGUE, TOP_HEAVY, AVOID_4TH, SCORE_HEAVY)
      - 25% smooth convex interpolation between two presets
      - 30% continuous Dirichlet-gap monotone rank vector + optional score weight
    """
    u = _rand_float(rng)
    if u < 0.45:
        name = _rand_choice(rng, _ANCHOR_NAMES, _ANCHOR_PROBS)
        return PRESETS[name].copy()
    if u < 0.70:
        a = _rand_choice(rng, _ANCHOR_NAMES)
        b = _rand_choice(rng, _ANCHOR_NAMES)
        lam = _rand_float(rng)
        return normalize_settlement(lam * PRESETS[a] + (1.0 - lam) * PRESETS[b])

    # Continuous monotone rank gaps d = (d12, d23, d34) >= 0 -> r = (d12+d23+d34, d23+d34, d34, 0)
    d = _rand_dirichlet3(rng, alpha=0.7)
    r = np.array([d[0] + d[1] + d[2], d[1] + d[2], d[2], 0.0], dtype=np.float64)
    r = r - r.mean()
    rms = math.sqrt(float(np.mean(r * r))) + NORM_EPS
    r = r / rms

    # 40% pure-rank rules (w_score = 0), 60% score-bearing rules spanning gentle to score-heavy
    if _rand_float(rng) < 0.40:
        w_score = 0.0
    else:
        # Log-uniform in [0.03, 1.5] covers Saint3 (~0.06), M-League (~0.25), and Score-heavy (~1.5)
        w_score = math.exp(math.log(0.03) + _rand_float(rng) * (math.log(1.5) - math.log(0.03)))
    return normalize_settlement(np.array([r[0], r[1], r[2], r[3], w_score], dtype=np.float32))


def utility_from_perm_probs_and_score(perm_probs, score_pred, w, *, seat: int = 0):
    """Exact utility sum_r P(rank=r) * w_r + w_score * score_pred from permutation probabilities.

    Args:
        perm_probs: [..., 24] probability distribution over permutations (torch.Tensor or np.ndarray).
        score_pred: None, or [...] scalar score prediction for `seat`, or [..., 4] per-seat score predictions.
        w: [5] or [..., 5] settlement vector.
        seat: seat index inside the permutation (default 0 = self for relative-seat permutations).
    """
    is_torch = torch.is_tensor(perm_probs) or torch.is_tensor(w) or torch.is_tensor(score_pred)
    if is_torch:
        p = perm_probs.float() if torch.is_tensor(perm_probs) else torch.as_tensor(perm_probs, dtype=torch.float32)
        dev = p.device
        wt = w.to(device=dev, dtype=torch.float32) if torch.is_tensor(w) else torch.as_tensor(w, device=dev, dtype=torch.float32)
        onehot = _PERM_RANK_ONEHOT_TORCH[:, seat, :].to(device=dev, dtype=torch.float32)  # [24, 4]
        rank_p = torch.matmul(p, onehot)  # [..., 4]
        u = (rank_p * wt[..., :4]).sum(dim=-1)
        if score_pred is not None:
            sp = score_pred.to(device=dev, dtype=torch.float32) if torch.is_tensor(score_pred) else torch.as_tensor(
                score_pred, device=dev, dtype=torch.float32)
            if sp.ndim == p.ndim and sp.shape[-1] == 4:
                sp = sp[..., seat]
            u = u + wt[..., 4] * sp
        return u

    p = np.asarray(perm_probs, dtype=np.float32)
    wn = np.asarray(w, dtype=np.float32)
    onehot = _PERM_RANK_ONEHOT_NP[:, seat, :]  # [24, 4]
    rank_p = np.matmul(p, onehot)  # [..., 4]
    u = np.sum(rank_p * wn[..., :4], axis=-1)
    if score_pred is not None:
        sp = np.asarray(score_pred, dtype=np.float32)
        if sp.ndim == p.ndim and sp.shape[-1] == 4:
            sp = sp[..., seat]
        u = u + wn[..., 4] * sp
    return u.astype(np.float32) if np.ndim(u) > 0 else float(u)


def utility_from_perm_and_score(perm_logp, score_pred, w, *, seat: int = 0):
    """Exact utility sum_r P(rank=r) * w_r + w_score * score_pred from permutation log-probs or logits.

    Uses numerically stable softmax so both normalized log-probs and unnormalized logits work cleanly.
    """
    is_torch = torch.is_tensor(perm_logp) or torch.is_tensor(w) or torch.is_tensor(score_pred)
    if is_torch:
        lp = perm_logp.float() if torch.is_tensor(perm_logp) else torch.as_tensor(perm_logp, dtype=torch.float32)
        p = torch.softmax(lp, dim=-1)
        return utility_from_perm_probs_and_score(p, score_pred, w, seat=seat)

    lp = np.asarray(perm_logp, dtype=np.float32)
    shifted = lp - np.max(lp, axis=-1, keepdims=True)
    e = np.exp(shifted)
    p = e / np.sum(e, axis=-1, keepdims=True)
    return utility_from_perm_probs_and_score(p, score_pred, w, seat=seat)


def utility_from_rank_and_score(rank, score_points, w):
    """Terminal game utility for a known final rank (0..3) and raw final points."""
    score_n = score_to_norm(score_points)
    if torch.is_tensor(rank) or torch.is_tensor(w):
        wt = w.float() if torch.is_tensor(w) else torch.as_tensor(w, dtype=torch.float32)
        rt = rank.long() if torch.is_tensor(rank) else torch.as_tensor(rank, dtype=torch.long, device=wt.device)
        st = score_n.to(device=wt.device, dtype=torch.float32) if torch.is_tensor(score_n) else torch.as_tensor(
            score_n, device=wt.device, dtype=torch.float32)
        if wt.ndim == 1:
            return wt[rt] + wt[4] * st
        return wt[..., :4].gather(-1, rt.unsqueeze(-1)).squeeze(-1) + wt[..., 4] * st

    wn = np.asarray(w, dtype=np.float32)
    rn = np.asarray(rank, dtype=np.int64)
    sn = np.asarray(score_n, dtype=np.float32)
    if wn.ndim == 1:
        val = wn[rn] + wn[4] * sn
    else:
        val = np.take_along_axis(wn[..., :4], rn[..., None], axis=-1).squeeze(-1) + wn[..., 4] * sn
    return float(val) if np.ndim(val) == 0 else val.astype(np.float32)


def rotate_table_w(seat_weights_4x5, seat):
    """Rotate [..., 4, 5] absolute-seat weights into [..., 20] = [w_self, w_shimo, w_toimen, w_kami].

    Supports single table (`seat_weights_4x5: [4, 5], seat: int`) and batched tables
    (`seat_weights_4x5: [B, 4, 5], seat: [B]`), for both numpy and torch.
    """
    if torch.is_tensor(seat_weights_4x5) or torch.is_tensor(seat):
        wt = seat_weights_4x5.float() if torch.is_tensor(seat_weights_4x5) else torch.as_tensor(
            seat_weights_4x5, dtype=torch.float32)
        if wt.ndim == 2:
            s = int(seat)
            idx = torch.tensor([(s + j) % 4 for j in range(4)], dtype=torch.long, device=wt.device)
            return wt.index_select(0, idx).reshape(TABLE_SETTLEMENT_DIM)
        st = seat.to(device=wt.device, dtype=torch.long) if torch.is_tensor(seat) else torch.as_tensor(
            seat, device=wt.device, dtype=torch.long)
        offs = torch.arange(4, device=wt.device, dtype=torch.long)[None, :]
        idx = (st[:, None] + offs) % 4  # [B, 4]
        gathered = wt.gather(1, idx[:, :, None].expand(-1, -1, SETTLEMENT_DIM))
        return gathered.reshape(wt.shape[0], TABLE_SETTLEMENT_DIM)

    wn = np.asarray(seat_weights_4x5, dtype=np.float32)
    if wn.ndim == 2:
        s = int(seat)
        idx = [(s + j) % 4 for j in range(4)]
        return wn[idx].reshape(TABLE_SETTLEMENT_DIM).copy()
    sn = np.asarray(seat, dtype=np.int64)
    idx = (sn[:, None] + np.arange(4, dtype=np.int64)[None, :]) % 4  # [B, 4]
    gathered = np.take_along_axis(wn, idx[:, :, None], axis=1)
    return gathered.reshape(wn.shape[0], TABLE_SETTLEMENT_DIM).astype(np.float32)


@dataclass
class TableRoster:
    """Description of one 4-seat table assignment for multi-settlement rollout."""

    kind: str  # "hetero" | "homo" | "anchor"
    seat_roles: tuple[str, str, str, str]  # "learner" | "snapshot:<idx>" | "anchor:<name>"
    seat_weights: np.ndarray  # [4, 5] float32 normalized
    learner_seats: tuple[int, ...]
    anchor_name: str | None = None
    snapshot_paths: tuple[str | None, str | None, str | None, str | None] = (None, None, None, None)


class TableSchedule:
    """Schedules 4-seat multi-objective self-play + external strong anchor tables.

    Default composition:
      - 80% 4-seat multi-objective self-play (50% heterogeneous 4-w + 50% homogeneous same-w,
        mixing current policy and historical EMA snapshots when available)
      - 20% external strong anchors (e.g. M-Deep / M-DQN), linearly annealed from
        `anchor_frac_start` -> `anchor_frac_end` over `anchor_anneal_iters` iterations.
    """

    def __init__(
        self,
        *,
        anchor_frac_start: float = 0.20,
        anchor_frac_end: float = 0.05,
        anchor_anneal_iters: int = 500,
        hetero_frac: float = 0.50,
        snapshot_table_frac: float = 0.25,
        snapshot_seats_per_table: int = 1,
        anchor_learner_seats: int = 1,
    ):
        self.anchor_frac_start = float(anchor_frac_start)
        self.anchor_frac_end = float(anchor_frac_end)
        self.anchor_anneal_iters = int(anchor_anneal_iters)
        self.hetero_frac = float(hetero_frac)
        self.snapshot_table_frac = float(snapshot_table_frac)
        self.snapshot_seats_per_table = int(max(0, min(3, snapshot_seats_per_table)))
        self.anchor_learner_seats = int(max(1, min(3, anchor_learner_seats)))

    def anchor_frac(self, iteration: int) -> float:
        if self.anchor_anneal_iters <= 0:
            return self.anchor_frac_end
        t = min(1.0, max(0.0, float(iteration) / float(self.anchor_anneal_iters)))
        return self.anchor_frac_start + t * (self.anchor_frac_end - self.anchor_frac_start)

    def sample_roster(
        self,
        rng,
        iteration: int,
        *,
        external_opponents: list | None = None,
        snapshots: list[str] | None = None,
        anchor_seat_rotation: int = 0,
    ) -> TableRoster:
        """Sample a single 4-seat TableRoster."""
        ext = [o for o in (external_opponents or []) if not getattr(o, "eval_only", False) and getattr(o, "weight", 1.0) > 0]
        snaps = list(snapshots or [])
        p_anchor = self.anchor_frac(iteration) if ext else 0.0

        if _rand_float(rng) < p_anchor:
            weights = [float(getattr(o, "weight", 1.0)) for o in ext]
            opp = _rand_choice(rng, ext, weights)
            opp_name = getattr(opp, "name", str(opp))
            n_learn = self.anchor_learner_seats
            rot = int(anchor_seat_rotation) % 4
            l_seats = tuple((rot + j) % 4 for j in range(n_learn))
            roles = [f"anchor:{opp_name}"] * 4
            sw = np.stack([SYM_RANK.copy() for _ in range(4)], axis=0)
            for s in l_seats:
                roles[s] = "learner"
                sw[s] = sample_settlement(rng)
            return TableRoster(
                kind="anchor",
                seat_roles=tuple(roles),
                seat_weights=sw.astype(np.float32),
                learner_seats=tuple(sorted(l_seats)),
                anchor_name=opp_name,
            )

        # Self-play table: 50% heterogeneous 4-w, 50% homogeneous same-w
        is_hetero = _rand_float(rng) < self.hetero_frac
        if is_hetero:
            sw = np.stack([sample_settlement(rng) for _ in range(4)], axis=0)
            kind = "hetero"
        else:
            w_shared = sample_settlement(rng)
            sw = np.repeat(w_shared[None, :], 4, axis=0)
            kind = "homo"

        roles = ["learner"] * 4
        snap_paths: list[str | None] = [None, None, None, None]
        if snaps and self.snapshot_table_frac > 0.0 and self.snapshot_seats_per_table > 0:
            if _rand_float(rng) < self.snapshot_table_frac:
                # Choose which seats use historical EMA snapshots; remaining seats train as learner
                order = list(range(4))
                if isinstance(rng, np.random.Generator):
                    rng.shuffle(order)
                else:
                    rng.shuffle(order)
                for s in order[: self.snapshot_seats_per_table]:
                    sp = _rand_choice(rng, snaps)
                    roles[s] = f"snapshot:{sp}"
                    snap_paths[s] = sp

        l_seats = tuple(s for s in range(4) if roles[s] == "learner")
        return TableRoster(
            kind=kind,
            seat_roles=tuple(roles),
            seat_weights=sw.astype(np.float32),
            learner_seats=l_seats,
            snapshot_paths=tuple(snap_paths),
        )

    def sample_batch(
        self,
        n_tables: int,
        rng,
        iteration: int,
        *,
        external_opponents: list | None = None,
        snapshots: list[str] | None = None,
    ) -> list[TableRoster]:
        return [
            self.sample_roster(
                rng,
                iteration,
                external_opponents=external_opponents,
                snapshots=snapshots,
                anchor_seat_rotation=i % 4,
            )
            for i in range(n_tables)
        ]
