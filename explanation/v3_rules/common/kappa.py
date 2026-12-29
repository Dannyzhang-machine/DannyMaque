"""Off-diagonal single-rating fit and paired wall bootstrap for directed payoffs."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=32)
def _design(n):
    if n < 2:
        raise ValueError("At least two strategies are required")
    i, j = np.where(~np.eye(n, dtype=bool))
    a = np.zeros((len(i), n))
    a[np.arange(len(i)), i] = 1
    a[np.arange(len(i)), j] = -1
    pinv = np.linalg.pinv(a)
    return i, j, pinv, a @ pinv


def _subset(m, idx):
    m = np.asarray(m, dtype=float)
    idx = np.asarray(idx, dtype=int)
    if m.ndim < 2 or m.shape[-1] != m.shape[-2]:
        raise ValueError("Expected square trailing matrix dimensions")
    if idx.ndim != 1 or np.unique(idx).size != idx.size or np.any(idx < 0) or np.any(idx >= m.shape[-1]):
        raise ValueError("Expected distinct in-range strategy indices")
    return m[..., idx[:, None], idx]


def _components(m, idx):
    sub = _subset(m, idx)
    i, j, pinv, h = _design(len(idx))
    y = sub[..., i, j]
    # Same directed rows, no intercept, and same projection as bounds/scripts/k3.py.
    residual = y - y @ h.T
    return y, residual, pinv


def _norms(residual):
    return np.sqrt(np.mean(residual**2, axis=-1)), np.max(np.abs(residual), axis=-1)


def fit(m, idx):
    """Return (kappa_rms, kappa_max), preserving all leading batch dimensions."""
    return _norms(_components(m, idx)[1])


def wall_weights(n_walls, boot=10000, seed=2026112900):
    """Draw paired wall frequencies once for all cells, as in bounds.py."""
    return np.random.default_rng(seed).multinomial(
        n_walls, np.full(n_walls, 1 / n_walls), size=boot
    ) / n_walls


def wall_matrices(v, weights):
    """Reduce (base, opponent, wall) values to the mean and bootstrap matrices."""
    v = np.asarray(v, dtype=float)
    b = weights @ v.reshape(-1, v.shape[-1]).T
    return v.mean(axis=-1), b.reshape(-1, *v.shape[:2])


def hodge_cycle_share(m, idx):
    """Cycle energy of the antisymmetric flow, as in explanation/v2/report.py:matrix_fit."""
    sub = _subset(m, idx)
    flow = (sub - sub.swapaxes(-1, -2)) / 2
    # For the complete graph this row mean is the zero-sum least-squares potential.
    potential = flow.mean(axis=-1)
    cyclic = flow - potential[..., :, None] + potential[..., None, :]
    denominator = np.mean(flow**2, axis=(-1, -2))
    return np.divide(np.mean(cyclic**2, axis=(-1, -2)), denominator,
                     out=np.zeros_like(denominator), where=denominator > 1e-20)


def _share(y, residual):
    total = np.sum((y - y.mean(axis=-1, keepdims=True))**2, axis=-1)
    return np.divide(np.sum(residual**2, axis=-1), total,
                     out=np.zeros_like(total), where=total > 0)


def summarize(m, b, idx):
    """Fit the observed matrix, bootstrap matrices and centered noise on one scale."""
    y, res, pinv = _components(m, idx)
    by, bres, _ = _components(b, idx)
    rms, mx = _norms(res)
    brms, bmax = _norms(bres)
    nrms, nmax = fit(b - m, idx)
    noise = np.mean(nrms**2)
    share = _share(y, res)
    rating = pinv @ y
    return dict(
        kappa_rms=float(rms), kappa_max=float(mx),
        p_rms=float(np.mean(nrms >= rms)), p_max=float(np.mean(nmax >= mx)),
        noise_corrected_rms=float(np.sqrt(max(rms**2 - noise, 0))),
        nc_rms_upper95=float(np.quantile(np.sqrt(np.clip(brms**2 - noise, 0, None)), .975)),
        boot_kappa_max_upper95=float(np.quantile(bmax, .975)),
        interaction_share=float(share), r2_single=float(1 - share),
        rating=rating.tolist(), rating_spread=float(np.ptp(rating)),
        interaction_share_ci95=np.quantile(_share(by, bres), [.025, .975]).tolist(),
        hodge_cycle_share=float(hodge_cycle_share(m, idx)),
        hodge_cycle_share_ci95=np.quantile(hodge_cycle_share(b, idx), [.025, .975]).tolist(),
    )
