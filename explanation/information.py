"""Exact finite reference for the value of identity at a fixed public history.

mass[t,h] is unnormalized joint mass at this history. Columns of payoff[h,a]
are returns under the same continuation. Hidden states must be sufficient for
these returns (include opponent type in the state if it affects continuation).
"""
import numpy as np


def identity_value(mass, payoff):
    mass = np.asarray(mass, dtype=float)
    payoff = np.asarray(payoff, dtype=float)
    if mass.ndim != 2 or payoff.ndim != 2 or mass.shape[1] != payoff.shape[0]:
        raise ValueError("expected mass[type,state] and payoff[state,action]")
    if not mass.size or not payoff.size or not np.isfinite(payoff).all():
        raise ValueError("finite nonempty game required")
    if not np.isfinite(mass).all() or (mass < 0).any() or mass.sum() <= 0:
        raise ValueError("joint mass must be finite, nonnegative and nonzero")
    joint = mass / mass.sum()
    weights = joint.sum(axis=1)
    supported = weights > 0
    weights = weights[supported]
    known = joint[supported] / weights[:, None]
    unknown = weights @ known
    log_ratio = np.zeros_like(known)
    rows, cols = np.nonzero(known)
    log_ratio[rows, cols] = np.log(known[rows, cols] / unknown[cols])
    expected_tv = weights @ (abs(known - unknown).sum(axis=1) / 2)
    public_values = unknown @ payoff
    specific_values = known @ payoff
    gain = weights @ specific_values.max(axis=1) - public_values.max()
    return dict(identity_nats=float(weights @ (known * log_ratio).sum(axis=1)),
                value_gain=float(gain), tv_bound=float(np.ptp(payoff) * expected_tv),
                public_action=int(public_values.argmax()),
                type_actions=specific_values.argmax(axis=1).tolist(),
                supported_types=np.flatnonzero(supported).tolist())
