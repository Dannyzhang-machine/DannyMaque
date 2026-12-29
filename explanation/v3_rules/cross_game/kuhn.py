"""N-player Kuhn. Deal distinct cards from 0..N, ante one each. Before
the first bet each seat checks or bets one. After a bet the other N-1 seats
respond in cyclic order (including earlier checkers). Highest live card takes
the pot. Rank every seat by net chips, sharing ranks on ties. Enumerate chance
and all behavioral actions; columns of the PMF are in physical seat order.
"""
from functools import lru_cache
from itertools import permutations, product

import numpy as np


NAMES2 = ("eq_alpha0", "eq_alpha1_3", "maniac", "tight", "station", "timid", "uniform")
NAMES4 = ("selective", "balanced_bluff", "maniac", "tight", "station", "timid", "uniform")


def probabilities(n, style, seat):
    """Two independent action tables indexed by private card: bet and call."""
    card = np.arange(n + 1)
    if n == 2 and style in (0, 1):
        alpha = style / 3
        if seat == 0:
            return [alpha, 0, 3 * alpha], [0, alpha + 1/3, 1]
        return [1/3, 0, 1], [0, 1/3, 1]
    if style == 6:
        return np.full(n+1, 0.5), np.full(n+1, 0.5)
    # Lowest cards below the bet threshold bluff at the stated frequency.
    bet_at, call_at, bluff = {
        0: (4, 3, 0.05), 1: (3, 3, 0.22), 2: (0, 0, 0),
        3: (n, n, 0), 4: (n+1, 0, 0), 5: (n+1, n+1, 0),
    }[style]
    return np.where(card >= bet_at, 1., bluff), (card >= call_at).astype(float)


@lru_cache(None)
def paths(n, scale=1, fee=0):
    """G2 variant: chips are in units of 1/scale; the bettor also pays a
    non-refundable fee (scaled units) that does not enter the pot. Defaults
    reproduce E4 exactly."""
    deals = np.array(list(permutations(range(n+1), n)))
    histories = []
    def terminal(bettor, callers):
        live = list(range(n)) if bettor is None else [bettor, *callers]
        cost = np.full(n, scale, dtype=int)
        if bettor is not None:
            cost[live] += scale
        winner = np.array(live)[np.argmax(deals[:, live], axis=1)]
        chips = np.tile(-cost, (len(deals), 1))
        chips[np.arange(len(deals)), winner] += cost.sum()
        if bettor is not None:
            chips[:, bettor] -= fee
        return chips
    histories.append(([(p, 0, False) for p in range(n)], terminal(None, [])))
    for bettor in range(n):
        others = [(bettor+s) % n for s in range(1, n)]
        for calls in product((False, True), repeat=n-1):
            hist = [(p, 0, False) for p in range(bettor)] + [(bettor, 0, True)]
            hist += [(p, 1, call) for p, call in zip(others, calls)]
            histories.append((hist, terminal(bettor, [p for p, c in zip(others, calls) if c])))
    chips, indices = np.unique(np.concatenate([s for _, s in histories]), axis=0, return_inverse=True)
    return deals, chips, [(h, ids) for (h, _), ids in zip(histories, indices.reshape(len(histories), -1))]


def exact_cell(n, i, j, honest=False, fee=0.0):
    """honest (G2 C1b): only the two highest cards may bet; other cards' bet
    probability is forced to 0 by the rule (calls unchanged). fee (G2 C1c):
    the bettor pays fee chips outside the pot."""
    scale = 1
    while abs(fee*scale - round(fee*scale)) > 1e-12:
        scale *= 2
    deals, chips, histories = paths(n, scale, int(round(fee*scale)))
    masses = []
    for focal in range(n):
        policy = np.array([probabilities(n, i if p == focal else j, p) for p in range(n)])
        if honest:
            policy[:, 0, :n-1] = 0.
        mass = np.zeros(len(chips))
        for history, ids in histories:
            prob = np.full(len(deals), 1 / len(deals))
            for seat, action, yes in history:
                chance = policy[seat, action, deals[:, seat]]
                prob *= chance if yes else 1 - chance
            mass += np.bincount(ids, weights=prob, minlength=len(chips))
        np.testing.assert_allclose(mass.sum(), 1, atol=1e-13)
        masses.append(mass)
    return {"chips": chips, "mass": np.array(masses)}
