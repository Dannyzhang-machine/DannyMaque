"""Thin adapter to the shared estimator. Stream common-wall weights in
bounded batches; every cell and both payoff scales use identical draws."""
import importlib
import sys
from pathlib import Path

import numpy as np


def load_common():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        return importlib.import_module("common.kappa")
    except ModuleNotFoundError as exc:
        if exc.name not in ("common", "common.kappa"):
            raise
        return None


def interaction(common, matrix):
    # summarize owns the share denominator and the zero-variance convention.
    return common.summarize(matrix, matrix[None], np.arange(len(matrix)))["interaction_share"]


def paired_boot(common, rank, raw, count):
    n, _, reps = rank.shape
    rng = np.random.default_rng(2026112900)
    blocks = np.empty((2, count, n, n))
    if count < 1:
        raise ValueError("bootstrap count must be positive")
    batch = max(1, min(count, 1_000_000 // reps))
    for start in range(0, count, batch):
        stop = min(start+batch, count)
        weights = common.wall_weights(reps, boot=stop-start, seed=rng)
        for target, values in zip(blocks, (rank, raw)):
            _, target[start:stop] = common.wall_matrices(values, weights)
    return blocks


def calculate(common, matrix, bootstrap, sigma):
    idx = np.arange(len(matrix))
    result = common.summarize(matrix, matrix[None] if bootstrap is None else bootstrap, idx)
    if bootstrap is None:
        # A census has no sampling test; its centered estimation error is zero.
        result.update(p_rms=None, p_max=None, noise_corrected_rms=result["kappa_rms"])
    result["kappa_rms/sigma_single"] = result["kappa_rms"]/sigma if sigma else None
    result["rating_spread/sigma_single"] = result["rating_spread"]/sigma if sigma else None
    return result
