"""Reproduce the private-dice comparisons and the exploratory cycle profile (S6.3).

Run with Python 3 and NumPy. No match files, solver or random draws are needed.
Each row is (reroll through, offer from, accept from, bluff probability in 20ths).
"""
from itertools import product
from math import comb

import numpy as np


FIXED = np.array([
    (6, 8, 6, 2), (6, 6, 5, 10), (6, 8, 8, 0), (6, 8, 3, 0),
    (5, 7, 7, 5), (7, 8, 9, 0), (4, 8, 6, 0)
], dtype=np.int64)
GRID = np.array(list(product(range(4, 8), range(5, 14), range(3, 12), (0, 2, 5, 10))),
                dtype=np.int64)
DICE = np.arange(2, 13, dtype=np.int64)
COUNTS = 6 - abs(DICE - 7)
H = 36**2
# F[x,y] / H is the expected sign of the score gap after the last rolls.
GAP = DICE[:, None] - DICE
F = (np.sign(GAP[:, :, None, None] + GAP) * np.outer(COUNTS, COUNTS)).sum((2, 3))
DEN = 4 * H * (H * 20)**2   # half a rank per win, two equiprobable seat orders


def exact(pool, cutoff):
    """Return integer numerators of rank advantages and effective policy codes."""
    reroll, offer, accept, bluff = pool.T[:, :, None]
    # Denominator 36**2 includes a dummy second roll on paths without a reroll.
    mass = COUNTS * (36 * (DICE > reroll) + ((DICE <= reroll) * COUNTS).sum(1, keepdims=True))
    assert np.all(mass.sum(1) == H)
    prob = np.where(DICE >= offer, 20, bluff) * (DICE >= cutoff)
    decline = (DICE < accept)
    all_rolls = mass * 20
    bets = mass * prob
    # An accepted double preserves rank. Only a refusal changes the sign payoff.
    first = (all_rolls @ F @ all_rolls.T
             + bets @ (H - F) @ (all_rolls * decline).T
             - ((all_rolls - bets) * decline) @ (H + F) @ bets.T)
    diff = first - first.T
    assert np.abs(diff).max() <= DEN // 2
    return diff, np.column_stack((mass, prob, decline))


def solve(cutoff):
    """Repeat the rank optimization in S6.3, with the original tie convention."""
    pool = FIXED.copy()
    for sweep in range(1, 21):
        previous = pool.copy()
        for i in (0, 1, 5):
            opponents = np.delete(pool, i, axis=0)
            # Evaluate the grid against the six fixed opponents for this update.
            blocks = []
            for start in range(0, len(GRID), 64):
                block = np.vstack((GRID[start:start+64], opponents))
                mat, _ = exact(block, cutoff)
                blocks.append(mat[:-6, -6:].sum(1))
            sums = np.concatenate(blocks)
            current = np.flatnonzero((GRID == pool[i]).all(axis=1)).item()
            if sums[current] < sums.max():
                pool[i] = GRID[sums.argmax()]
        if np.array_equal(previous, pool):
            return pool, sweep
    raise RuntimeError("Grid updates did not stabilize")


def seven_policies():
    fixed = []
    for cutoff in (2, 8):
        learned, sweeps = solve(cutoff)
        assert sweeps == 2
        for name, policies in (("fixed", FIXED), ("adapted", learned)):
            m, _ = exact(policies, cutoff)
            best = m.max(0)
            possible = (m == best).any(axis=1)
            loss = (best - m[possible]).max() / DEN
            interaction = np.ptp(m[:, None, :] - m[None, :, :], axis=2).max() / DEN
            s = m.mean(1) / DEN
            e = m / DEN - s[:, None] + s[None, :]
            rms = np.mean(e[~np.eye(len(m), dtype=bool)]**2)**.5
            assert 0 <= loss <= interaction <= 4 * np.abs(e).max() + 1e-12
            print(f"{name} cutoff={cutoff}  RMS={rms:.7f}  I_max={interaction:.7f}  G_max={loss:.7f}")
            if name == "fixed":
                fixed.append(m)
                wins = (m > 0).sum(axis=1)
                np.testing.assert_array_equal(np.sort(wins), np.arange(7))
                print("  order (one-based)", np.argsort(-wins)+1, "best rows", m.argmax(axis=0)+1)
                assert np.all((m == best).sum(0) == 1)
                assert round(loss, 4) == (.0720 if cutoff == 2 else 0.)
            else:
                assert round(rms, 4) == (.0156 if cutoff == 2 else .0028)
    np.testing.assert_array_equal(np.sign(fixed[0]), np.sign(fixed[1]))


def cycles(m):
    """Count strict cycles and average the sum of their three winning margins."""
    # Products and their sum are integers far below the binary64 exact limit.
    adj = (m > 0).astype(np.float64)
    paths = adj @ adj
    closed = (paths * adj.T).sum()
    assert closed % 3 == 0
    n = int(closed // 3)
    total = (paths * np.maximum(m.T / DEN, 0)).sum()
    return n, total / n if n else 0.


def membership_range(group, new_group, strength):
    """Smallest and largest possible overlap, over all ways of breaking ties."""
    lo, hi = 0, 0
    for score in np.unique(strength[new_group]):
        block = np.flatnonzero(strength == score)
        slots = np.isin(block, new_group).sum()
        old = np.isin(block, group).sum()
        lo += max(0, slots + old - len(block))
        hi += min(slots, old)
    return int(lo), int(hi)


def profile(original, restricted, parts):
    # Rank on integer row sums. Equal row sums here always mean identical
    # payoff rows, so tie-breaking cannot affect the re-ranked cycle counts.
    scores = original.sum(1)
    updated = restricted.sum(1)
    assert len(np.unique(scores)) == len(scores)
    assert len(np.unique(updated)) == len(np.unique(restricted, axis=0))
    groups = np.array_split(np.argsort(scores, kind="stable"), parts)
    regrouped = np.array_split(np.argsort(updated, kind="stable"), parts)
    out = []
    for group, new_group in zip(groups, regrouped):
        idx = np.ix_(group, group)
        x, y = cycles(original[idx])[0], cycles(restricted[idx])[0]
        z = cycles(restricted[np.ix_(new_group, new_group)])[0]
        total = comb(len(group), 3)
        bounds = membership_range(group, new_group, updated)
        print(f"{len(group):4} {total:9}  {x:7} ({100*x/total:.4f}%)  {y:7} ({100*y/total:.4f}%)"
              f"  regrouped {z:7} ({100*z/total:.4f}%)  overlap {bounds}")
        out.append((x, y, z, bounds))
    return out


def cycle_profile():
    full, codes = exact(GRID, 2)
    limited, recoded = exact(GRID, 8)
    assert len(np.unique(codes, axis=0)) == len(GRID) == 1296
    print("All triples", comb(len(GRID), 3), "cycle count, mean sum under each rule",
          cycles(full), cycles(limited))
    print("Fixed groups from unrestricted strength, weakest first")
    counts = profile(full, limited, 5)
    assert [entry[:3] for entry in counts] == [
        (5210, 12709, 13852), (237578, 96299, 286666), (225008, 85681, 418626),
        (11665, 10255, 43681), (3260, 1330, 1536)]
    assert counts[2][3] == (111, 115)
    # For every restricted behavior, choose the parameter tuple that never
    # offers below eight if restriction makes the offer automatic at eight.
    keep = (GRID[:, 1] > 8) | ((GRID[:, 1] == 8) & (GRID[:, 3] == 0))
    assert keep.sum() == 756
    np.testing.assert_array_equal(np.unique(recoded[keep], axis=0), np.unique(recoded, axis=0))
    idx = np.ix_(keep, keep)
    print("One representative per restricted behavior, bands recomputed before the change")
    print("Cycle count, mean sum under each rule", cycles(full[idx]), cycles(limited[idx]))
    profile(full[idx], limited[idx], 5)
    for parts in (3, 4, 6):
        print(f"Sensitivity to {parts} bands, original grid")
        profile(full, limited, parts)


if __name__ == "__main__":
    seven_policies()
    cycle_profile()
