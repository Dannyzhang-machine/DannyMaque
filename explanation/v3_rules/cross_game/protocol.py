"""Seat-balanced estimands and true single-play moments (not rep variances)."""
from itertools import combinations
from statistics import NormalDist
import numpy as np

KS = (1, 4, 16, 64)
OFF = lambda n: ~np.eye(n, dtype=bool)


def focal_values(scores):
    """Last axes are rotation, physical seat. Midranks via pair comparisons."""
    focal = np.diagonal(scores, axis1=-2, axis2=-1)
    rank = 0.5 * np.sign(focal[..., None] - scores).sum(-1)
    return rank, focal - scores.mean(-1)


def observed(data):
    scores = data["scores"]
    rank, raw = focal_values(scores)
    dials = {}
    for k in KS:
        groups = len(scores) // k
        if groups:
            totals = scores[:groups*k].reshape(groups, k, *scores.shape[1:]).sum(1)
            rk, _ = focal_values(totals)
            dials[k] = (rk.mean(), np.square(rk).mean())
    return rank.mean(1), raw.mean(1), (np.square(rank).mean(), np.square(raw).mean()), dials


def difference_moments(delta, prob, k):
    """E sign(S_k), E sign(S_k)^2 by discrete polynomial convolution."""
    lo, hi = int(delta.min()), int(delta.max())
    base = np.bincount(delta-lo, weights=prob, minlength=hi-lo+1)
    mass = np.array([1.])
    for _ in range(k):
        mass = np.convolve(mass, base)
    signs = np.sign(np.arange(len(mass)) + k * lo)
    return mass @ signs, mass @ (signs**2)


def joint_sign(a, b, prob, k):
    """Exact finite PMF convolution up to FFT roundoff; two opponents suffice
    for the second moment of the focal sum of pairwise comparisons."""
    amin, bmin = int(a.min()), int(b.min())
    ar, br = int(a.max())-amin, int(b.max())-bmin
    shape = (k*ar+1, k*br+1)
    base = np.zeros((ar+1, br+1))
    np.add.at(base, (a-amin, b-bmin), prob)
    if k == 1:
        power = base
    else:
        freq = np.fft.rfft2(base, s=shape, axes=(0, 1))
        power = np.fft.irfft2(freq**k, s=shape, axes=(0, 1))
    x = np.sign(np.arange(shape[0]) + k*amin)
    y = np.sign(np.arange(shape[1]) + k*bmin)
    return np.einsum("i,ij,j->", x, power, y, optimize=False)


def exact(data):
    chips, mass = data["chips"], data["mass"]
    seats = chips.shape[1]
    dials = {k: np.zeros(2) for k in KS}
    raw = raw2 = 0.
    for f, weights in enumerate(mass):
        live = weights > 0
        p, outcomes = weights[live], chips[live]
        centered = outcomes[:, f] - outcomes.mean(1)
        raw += p @ centered / seats
        raw2 += p @ (centered**2) / seats
        deltas = [outcomes[:, f] - outcomes[:, s] for s in range(seats) if s != f]
        for k in KS:
            mean, second = np.sum([difference_moments(d, p, k) for d in deltas], axis=0)
            for a, b in combinations(deltas, 2):
                second += 2*joint_sign(a, b, p, k)
            dials[k] += np.array([mean/2, second/4]) / seats
    return np.array([dials[1][0]]), np.array([raw]), (dials[1][1], raw2), dials


def probit(matrix, seats):
    q = np.clip(0.5 + matrix/(seats-1), 1e-4, 1-1e-4)
    return np.vectorize(NormalDist().inv_cdf, otypes=[float])(q)


def dispersion(matrix, second):
    """Uniform mix of ordered, off-diagonal cells and physical rotations."""
    off = OFF(len(matrix))
    means = matrix[off]
    total = max(0., second[off].mean() - means.mean()**2)
    noise = np.clip(1 - means.var()/total, 0, 1) if total > 0 else None
    return np.sqrt(total), noise
