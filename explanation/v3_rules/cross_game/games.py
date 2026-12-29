"""Monte Carlo games. Output axes are independent rep, focal seat rotation,
physical seat. A rep's random inputs are independent of cell and rotation.
Pig only banks on holding. A 1 loses the unbanked turn total. Play ends on
banking >=100; all placements use final banked scores. For the race, four
players receive strength plus independent N(0, sigma**2) score noise.
"""
from functools import lru_cache
import numpy as np

import connect
import kuhn

PIG = ("hold10", "hold15", "hold20", "hold25", "hold30", "finish20", "random30", "adaptive")
MUS = np.arange(-1.5, 1.51, 0.5)
RACE = tuple(f"mu{m:+.1f}" for m in MUS)
# name: seats, policy names, full independent rep count (zero = exact)
GAMES = {"kuhn2": (2, kuhn.NAMES2, 0), "kuhn4": (4, kuhn.NAMES4, 0),
         "pig2": (2, PIG, 20000), "pig4": (4, PIG, 10000),
         "connect4": (2, connect.NAMES, 2000)}
GAMES.update({f"race{s}": (4, RACE, 20000) for s in ("0.1", "1", "10")})

# G2 single-rule ablations (docs/design/G_story_completion_spec.md). Kept out of
# GAMES so that "--game all" and every E4 default are unchanged.
PIG_BASES = ((2, "hold20"), (7, "adaptive"))
TARGETS = ("leader", "last", "random", "never")
PIGT = tuple(f"{b}_{t}" for _, b in PIG_BASES for t in TARGETS)
TARGET_D = 5
KUHN_VARIANTS = {"kuhn4_honest": dict(honest=True), "kuhn4_fee0.25": dict(fee=0.25),
                 "kuhn4_fee0.5": dict(fee=0.5), "kuhn4_fee1": dict(fee=1.0)}
VARIANTS = {name: (4, kuhn.NAMES4, 0) for name in KUHN_VARIANTS}
VARIANTS.update({"pig4_cheap": (4, PIGT, 10000), "pig4_costly": (4, PIGT, 10000)})
ALL = {**GAMES, **VARIANTS}


@lru_cache(4096)
def pig_tape(seed, rep, block):
    # A uniform integer in 0..59 simultaneously gives an independent d6 and
    # 30% stop coin. Each block extends this rep's global roll stream.
    rng = np.random.default_rng([seed, 11, rep, block])
    return rng.integers(60, size=256, dtype=np.uint8).tobytes()


def pig_cell(n, i, j, reps, seed):
    """Threshold policies bank only at threshold, even near the finish.
    finish20 also banks when it can win. adaptive targets 20 plus one third
    of a positive deficit to the leading opponent (up to 40), or a win.
    The random policy decides after every non-busting roll.
    """
    result = np.empty((reps, n, n), dtype=np.int16)
    thresholds = (10, 15, 20, 25, 30, 20, 0, 20)
    for r in range(reps):
        for focal in range(n):
            score = [0] * n
            styles = [j] * n
            styles[focal] = i
            seat = turn = roll = 0
            while True:
                offset = roll % 256
                if offset == 0:
                    tape = pig_tape(seed, r, roll // 256)
                value = tape[offset]
                roll += 1
                die = value % 6 + 1
                if die != 1:
                    turn += die
                    style = styles[seat]
                    target = thresholds[style]
                    if style == 7:
                        target += min(20, (max(score) - score[seat]) // 3)
                    hold = value // 6 < 3 if style == 6 else turn >= target
                    if not (hold or (style in (5, 7) and score[seat] + turn >= 100)):
                        continue
                    score[seat] += turn
                    if score[seat] >= 100:
                        break
                turn = 0
                seat = (seat + 1) % n
            result[r, focal] = score
    return result


@lru_cache(4096)
def target_tape(seed, rep, block):
    # Independent stream for the random-target style, consumed once per
    # targeting decision; shared by all cells and rotations of a rep.
    rng = np.random.default_rng([seed, 13, rep, block])
    return rng.integers(240, size=256, dtype=np.uint8).tobytes()


def pig_target_cell(n, i, j, reps, seed, costly, audit=False):
    """G2 C2: Pig with a directed channel. On every bank a targeting style
    removes TARGET_D banked points from one opponent (leader = highest banked
    opponent, last = lowest, ties to the first seat after the banker; random =
    uniform opponent; never = no deduction; scores may go negative). cheap: the
    banker's own bank is unchanged. costly: the banker also banks TARGET_D less;
    a targeting style skips the deduction on a bank that would otherwise reach
    100 but not after the cost. Stop rules are those of the base style (hold20,
    adaptive) on the turn total, with the finishing check on the net bank.
    Rolls use the same tape as pig_cell, so 'never' styles reproduce it.
    """
    result = np.empty((reps, n, n), dtype=np.int16)
    banked = deducted = 0
    for r in range(reps):
        picks = 0
        for focal in range(n):
            score = [0] * n
            styles = [j] * n
            styles[focal] = i
            seat = turn = roll = 0
            while True:
                offset = roll % 256
                if offset == 0:
                    tape = pig_tape(seed, r, roll // 256)
                value = tape[offset]
                roll += 1
                die = value % 6 + 1
                if die != 1:
                    turn += die
                    base, mode = divmod(styles[seat], len(TARGETS))
                    style = PIG_BASES[base][0]
                    target = 20
                    if style == 7:
                        target += min(20, (max(score) - score[seat]) // 3)
                    cost = TARGET_D if (costly and mode != 3) else 0
                    if cost and score[seat] + turn >= 100 > score[seat] + turn - cost:
                        cost, mode = 0, 3
                    if not (turn >= target or (style == 7 and score[seat] + turn - cost >= 100)):
                        continue
                    others = [(seat + s) % n for s in range(1, n)]
                    victim = None
                    if mode == 0:
                        victim = max(others, key=lambda p: (score[p], -others.index(p)))
                    elif mode == 1:
                        victim = min(others, key=lambda p: (score[p], others.index(p)))
                    elif mode == 2:
                        if picks % 256 == 0:
                            ttape = target_tape(seed, r, picks // 256)
                        victim = others[ttape[picks % 256] % (n - 1)]
                        picks += 1
                    score[seat] += turn - cost
                    banked += turn
                    if victim is not None:
                        score[victim] -= TARGET_D
                        deducted += TARGET_D + cost
                    if score[seat] >= 100:
                        break
                turn = 0
                seat = (seat + 1) % n
            result[r, focal] = score
    if audit:
        return result, banked, deducted
    return result


def simulate(game, i, j, reps, seed, width=5):
    n = ALL[game][0]
    if game in KUHN_VARIANTS:
        return kuhn.exact_cell(n, i, j, **KUHN_VARIANTS[game])
    if game in ("pig4_cheap", "pig4_costly"):
        return {"scores": pig_target_cell(n, i, j, reps, seed, game == "pig4_costly")}
    if game.startswith("kuhn"):
        return kuhn.exact_cell(n, i, j)
    if game.startswith("pig"):
        scores = pig_cell(n, i, j, reps, seed)
    elif game == "connect4":
        scores = connect.play_cell(i, j, reps, seed, width)
    else:
        sigma = float(game[4:])
        rng = np.random.default_rng([seed, 31])
        noise = rng.normal(size=(reps, 1, n))
        strengths = np.full((n, n), MUS[j])
        np.fill_diagonal(strengths, MUS[i])
        scores = strengths + sigma * noise
    return {"scores": scores}
