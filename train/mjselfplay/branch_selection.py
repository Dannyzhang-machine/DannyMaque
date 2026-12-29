"""Visible-state branch selection for policy training and frozen continuations."""
from __future__ import annotations

import numpy as np

P_MIN = 0.05
CONTROL_FRACTION = 0.05
EXPLORE_FRACTION = 0.05
DRAWS = 8


def classify(prob, legal, p_min=P_MIN):
    """Inputs are in policy order. A tie at the boundary qualifies."""
    if not 0 < p_min <= 1:
        raise ValueError("p_min must be in (0, 1]")
    above = legal & (prob >= p_min)
    normal = above.sum(1) >= 2
    confident = (legal.sum(1) >= 2) & ~normal
    return above, normal, confident


def candidates(above, legal, audit, rng, explore_fraction=EXPLORE_FRACTION):
    """Keep every qualifying action. Audits compare the first two legal moves."""
    if not 0 <= explore_fraction <= 1:
        raise ValueError("invalid exploration probability")
    chosen = above.copy()
    chosen[audit] = legal[audit] & (legal[audit].cumsum(1) <= 2)
    # One additional uniformly selected legal action, never a replacement.
    tail = legal & ~chosen
    add = np.flatnonzero(~audit & tail.any(1) & (rng.random(len(audit)) < explore_fraction))
    extra = np.zeros_like(chosen)
    if len(add):
        scores = rng.random((len(add), tail.shape[1]))
        scores[~tail[add]] = -1
        extra[add, scores.argmax(1)] = True
        chosen |= extra
    return chosen, extra


def audit_quota(n_regular, n_confident, fraction=CONTROL_FRACTION):
    """Target a fraction of selected positions, never backfill with audits."""
    if not 0 <= fraction < 1:
        raise ValueError("invalid control fraction")
    return np.minimum(n_confident, n_regular * fraction / (1.0 - fraction))


def select_rollouts(p, mask, rng, keep, *, p_min=P_MIN,
                    control_fraction=CONTROL_FRACTION, explore_fraction=EXPLORE_FRACTION):
    """Return row indices, selection probabilities and masks in action ID order."""
    order = np.argsort(-np.where(mask, p, -np.inf), axis=1, kind="stable")
    legal = np.take_along_axis(mask, order, 1)
    prob = np.take_along_axis(p, order, 1)
    above, normal, confident = classify(prob, legal, p_min)
    # Retain the original uncertainty weighting on regular roots only.
    inc = np.where(normal, np.minimum(1.0, 1.5 * (1.0 - prob[:, 0])) * keep / 8, 0.0)
    inc = np.clip(inc, 0.0, 1.0)
    selected = rng.random(len(p)) < inc
    pool = np.flatnonzero(confident)
    quota = audit_quota(int(selected.sum()), len(pool), control_fraction)
    if quota:
        # Unbiased rounding even when the block contains fewer than 20 roots.
        count = int(np.floor(quota + rng.random()))
        selected[rng.choice(pool, count, replace=False)] = True
        inc[pool] = quota / len(pool)
    rows = np.flatnonzero(selected)
    audit = confident[rows]
    chosen, extra = candidates(above[rows], legal[rows], audit, rng, explore_fraction)
    ids = order[rows]
    cand = np.zeros_like(chosen)
    explore = np.zeros_like(extra)
    np.put_along_axis(cand, ids, chosen, 1)
    np.put_along_axis(explore, ids, extra, 1)
    return rows, inc[rows], cand, audit, explore


def select_training(b, cfg, rng):
    """Keep whole roots under the rollout budget. Only pad to the width used."""
    top_a = b["top_a"].cpu().numpy()
    top_p = b["top_p"].cpu().numpy()
    mask = b["mask"].cpu().numpy().astype(bool, copy=False)
    if top_a.shape != mask.shape or top_p.shape != mask.shape:
        raise ValueError("uncapped selection requires the full action distribution")
    legal = np.take_along_axis(mask, top_a, axis=1)
    above, normal, confident = classify(top_p, legal, float(cfg["p_min"]))
    rows = np.flatnonzero(normal)
    mode = cfg.get("weighting", "1-p")
    if mode == "uniform":
        rng.shuffle(rows)
    else:
        if mode not in ("1-p", "stakes"):
            raise ValueError(f"unsupported threshold weighting: {mode}")
        w = np.clip(1.0 - top_p[rows, 0], 1e-6, None)
        if mode == "stakes":
            late = ((b["at_turn"].cpu().numpy()[rows] >= cfg["stakes_turn"]) &
                    (b["shanten"].cpu().numpy()[rows] <= cfg["stakes_shanten"]))
            w *= np.where(late, cfg["stakes_boost"], 1.0)
        keys = np.log(np.maximum(rng.random(len(rows)), 1e-12)) / w
        rows = rows[np.argsort(-keys)]
    limit = int(cfg.get("max_positions", len(mask)))
    k = int(cfg["k"])
    budget = int(cfg["budget_jobs"])
    if k <= 0 or limit < 0 or budget < 0:
        raise ValueError("invalid branch budget or draw count")
    rows = rows[:limit]
    audit = np.zeros(len(rows), dtype=bool)
    active, extra = candidates(above[rows], legal[rows], audit, rng, cfg["explore_fraction"])
    pool = np.flatnonzero(confident)
    # For each prefix of the weighted order, reserve the actual cost of its
    # matched audits. An expensive root is never truncated to fit a budget.
    frac = float(cfg["control_fraction"])
    counts = np.arange(1, len(rows) + 1)
    audits = np.floor(audit_quota(counts, len(pool), frac) + 1e-10).astype(int)
    cost = (active.sum(1).cumsum() + 2 * audits) * k
    n = int(np.count_nonzero((cost <= budget) & (counts + audits <= limit)))
    n_audit = int(audits[n - 1]) if n else 0
    rows, active, extra = rows[:n], active[:n], extra[:n]
    if n_audit:
        checks = rng.choice(pool, n_audit, replace=False)
        checked = legal[checks] & (legal[checks].cumsum(1) <= 2)
        rows = np.concatenate((rows, checks))
        active = np.vstack((active, checked))
        extra = np.vstack((extra, np.zeros_like(checked)))
        perm = rng.permutation(len(rows))
        rows, active, extra = rows[perm], active[perm], extra[perm]
    audit = confident[rows]
    width = int(active.sum(1).max(initial=0))
    cand = np.full((len(rows), width), -1, dtype=np.int64)
    explore = np.zeros_like(cand, dtype=bool)
    r, j = np.nonzero(active)
    dst = active.cumsum(1)[r, j] - 1
    cand[r, dst] = top_a[rows[r], j]
    explore[r, dst] = extra[r, j]
    return dict(rows=rows, cand=cand, uncertain=normal, n_uncertain=int(normal.sum()),
                audit=audit, explore=explore, control_selected=n_audit,
                explore_selected=int(explore.sum()))
