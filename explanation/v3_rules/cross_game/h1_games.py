"""H1 single-rule small-game ablations (exact same E4/G2 protocol):
1. H1b: 2-player Dice Race with vs without Doubling Cube (exact enumeration):
   - cube2_off: 2-stage dice race (each player rolls 2d6, may reroll once by
     threshold, then rolls 1d6; highest total wins). Pure race, no cube.
   - cube2_on:  Same race + Backgammon-style doubling cube after stage 1
     (public win prob p; leader/first mover may double stakes 1->2; opponent
     takes or drops for -1). Tests whether adding a cheap stake-setting signal
     to a pure dice race creates strong bilinear interaction.
2. H1a: 4-player 5-trick Mini-Hearts (20 cards: 4 suits x ranks 0..4; each
   heart = 1 pt, spade-4 = 5 pts; total 10 pts; score = -penalty) on the EXACT
   SAME 8-policy pool across three single-rule variants:
   - hearts4_notarget: void players cannot slough penalty cards unless holding
     only penalty cards (targeting channel closed).
   - hearts4_cheap:    standard Hearts sloughing (lambda = 0, cheap targeting).
   - hearts4_costly:   sloughing a penalty card of value d off-suit onto another
     player's trick also penalizes the slougher by d (lambda = 1).
"""
from functools import lru_cache
import numpy as np

# ---------------------------------------------------------------------------
# H1b: Exact 2-player Dice Race with / without Doubling Cube
# ---------------------------------------------------------------------------

# 7 policies: (name, reroll_threshold_on_2d6, double_p_thresh, take_p_thresh)
# reroll_threshold: reroll initial 2d6 if sum <= thresh (opt is 6: E[2d6]=7).
# double_p_thresh: offer double if own public win prob >= thresh (>1 means never).
# take_p_thresh:   accept double if own public win prob >= thresh (0 means always take).
CUBE_POLICIES = (
    ("opt_cal",      6, 0.65, 0.25),  # optimal race + calibrated Backgammon cube
    ("opt_agg",      6, 0.45, 0.20),  # optimal race + aggressive/bluff doubler
    ("opt_tight",    6, 0.78, 0.35),  # optimal race + tight doubler / tight folder
    ("opt_station",  6, 0.75, 0.05),  # optimal race + stubborn taker
    ("sub_agg",      5, 0.40, 0.30),  # slightly suboptimal race + maniac doubler
    ("sub_tight",    7, 0.80, 0.40),  # slightly suboptimal race + fearful dropper
    ("weak_passive", 4, 2.00, 0.25),  # weaker race + never doubles
)
CUBE_NAMES = tuple(p[0] for p in CUBE_POLICIES)


@lru_cache(1)
def _two_d6_dist():
    """Probability distribution over sums 2..12 for 2d6."""
    counts = np.zeros(13, dtype=np.float64)
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            counts[d1 + d2] += 1.0
    return counts / 36.0


@lru_cache(1)
def _post_reroll_dist(thresh):
    """Distribution over post-reroll stage-1 total (2..12) when rerolling if <= thresh."""
    base = _two_d6_dist()
    p_reroll = base[: thresh + 1].sum()
    dist = base.copy()
    dist[: thresh + 1] = 0.0
    dist += p_reroll * base
    assert abs(dist.sum() - 1.0) < 1e-12
    return dist


@lru_cache(1)
def _stage2_win_matrix():
    """For stage-1 totals (a, b) in 2..12, exact (p_win_a, p_tie, p_win_b) after
    each player adds an independent 2d6 roll (giving smooth win probs across 0..1)."""
    d = _two_d6_dist()
    pw = np.zeros((13, 13), dtype=np.float64)
    pt = np.zeros((13, 13), dtype=np.float64)
    for a in range(2, 13):
        for b in range(2, 13):
            diff = a - b  # a wins if r_a - r_b > -diff
            w = t = 0.0
            for ra in range(2, 13):
                for rb in range(2, 13):
                    p = d[ra] * d[rb]
                    if a + ra > b + rb:
                        w += p
                    elif a + ra == b + rb:
                        t += p
            pw[a, b] = w
            pt[a, b] = t
    return pw, pt


def _cube_payoff_dist(pi, pj, cube_on):
    """Exact discrete payoff distribution for Seat 0 (policy pi) vs Seat 1 (policy pj).
    Payoffs lie in {-2, -1, 0, +1, +2} (integers). Returns prob array indexed by
    payoff + 2 (length 5) for Seat 0, plus mean payoff."""
    _, ri, di, ti = CUBE_POLICIES[pi]
    _, rj, dj, tj = CUBE_POLICIES[pj]
    dist_a = _post_reroll_dist(ri)
    dist_b = _post_reroll_dist(rj)
    pw, pt = _stage2_win_matrix()
    # Payoff support: -2, -1, 0, +1, +2 -> indices 0, 1, 2, 3, 4
    probs = np.zeros(5, dtype=np.float64)
    for a in range(2, 13):
        pa = dist_a[a]
        if pa == 0:
            continue
        for b in range(2, 13):
            pab = pa * dist_b[b]
            if pab == 0:
                continue
            w0 = pw[a, b]
            tie = pt[a, b]
            w1 = 1.0 - w0 - tie
            p0 = w0 + 0.5 * tie
            p1 = 1.0 - p0
            if not cube_on:
                probs[1] += pab * w1
                probs[2] += pab * tie
                probs[3] += pab * w0
            else:
                # Seat 0 acts first on the cube; if Seat 0 passes, Seat 1 may double.
                if p0 >= di:
                    # Seat 0 doubles; Seat 1 takes iff p1 >= tj
                    if p1 >= tj:
                        probs[0] += pab * w1
                        probs[2] += pab * tie
                        probs[4] += pab * w0
                    else:
                        probs[3] += pab  # Seat 1 drops -> Seat 0 wins +1
                elif p1 >= dj:
                    # Seat 1 doubles; Seat 0 takes iff p0 >= ti
                    if p0 >= ti:
                        probs[0] += pab * w1
                        probs[2] += pab * tie
                        probs[4] += pab * w0
                    else:
                        probs[1] += pab  # Seat 0 drops -> Seat 0 loses -1
                else:
                    probs[1] += pab * w1
                    probs[2] += pab * tie
                    probs[3] += pab * w0
    assert abs(probs.sum() - 1.0) < 1e-12
    return probs


def cube_exact_cell(i, j, cube_on, ks=(1, 4, 16, 64)):
    """Exact protocol-compatible cell matching kuhn.exact_cell output format."""
    # Focal sits in seat 0 (half) and seat 1 (half) for exact symmetry.
    p_s0 = _cube_payoff_dist(i, j, cube_on)          # focal = seat 0
    p_s1 = _cube_payoff_dist(j, i, cube_on)[::-1]    # focal = seat 1 (negated)
    p = 0.5 * (p_s0 + p_s1)
    vals = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    # In 2-player zero-sum: rank advantage = +0.5 if payoff > 0, -0.5 if < 0, 0 if tie.
    ranks = np.array([-0.5, -0.5, 0.0, 0.5, 0.5])
    rank_mean = float(p @ ranks)
    raw_mean = float(p @ vals)
    rank_sec = float(p @ (ranks ** 2))
    raw_sec = float(p @ (vals ** 2))
    # k-game sum distribution by exact discrete convolution!
    dial = {}
    for k in ks:
        conv = p.copy()
        for _ in range(k - 1):
            conv = np.convolve(conv, p)
        offset = 2 * k
        neg = float(conv[:offset].sum())
        pos = float(conv[offset + 1:].sum())
        rk = 0.5 * (pos - neg)
        rk_sec = 0.25 * (pos + neg)
        dial[k] = (rk, rk_sec)
    return {"rank": rank_mean, "raw": raw_mean, "seconds": (rank_sec, raw_sec), "dial": dial}


# ---------------------------------------------------------------------------
# H1a: 4-player 5-trick Mini-Hearts (20 cards: 4 suits x ranks 0..4)
# ---------------------------------------------------------------------------
# Card id c in 0..19: suit = c // 5 (0=C, 1=D, 2=S, 3=H), rank = c % 5 (0..4).
# Penalty: suit == 3 (Hearts) -> 1 pt each (5 pts); c == 14 (Spade-4) -> 5 pts. Total = 10 pts.
CARD_SUIT = tuple(c // 5 for c in range(20))
CARD_RANK = tuple(c % 5 for c in range(20))
CARD_PEN = tuple(5 if c == 14 else (1 if c // 5 == 3 else 0) for c in range(20))

# 8 policies on the EXACT SAME pool for all 3 variants (standard Mini-Hearts
# including Shoot-the-Moon: taking all 10 penalty pts in a hand gives 0 to the
# shooter and -10 to each of the other three seats):
#   (name, play_mode, slough_mode)
# play_mode:
#   0 = duck:      lead lowest non-penalty, follow highest card under current winner else lowest
#   1 = bleed_sp:  lead spades/high non-heart to flush S4, follow safely
#   2 = moon:      lead highest card & overtake tricks to attempt Shoot-the-Moon
#   3 = void_seek: lead from shortest non-heart suit to create voids early
# slough_mode (when void in lead suit):
#   0 = dump_any:    always dump highest penalty card (S4 first, then H)
#   1 = dump_leader: dump highest penalty ONLY if current trick winner is currently winning
#                    (lowest cumulative penalty so far; tie -> earliest seat after actor)
#   2 = dump_last:   dump highest penalty ONLY if current trick winner currently has the
#                    highest penalty (or already took points -> ruins moon shots!)
#   3 = never:       never slough penalty if any non-penalty card is available
HEARTS_POLICIES = (
    ("duck_never",      0, 3),
    ("duck_dump",       0, 0),
    ("duck_leader",     0, 1),
    ("duck_last",       0, 2),
    ("void_dump",       3, 0),
    ("void_leader",     3, 1),
    ("bleed_dump",      1, 0),
    ("moon_never",      2, 3),
)
HEARTS_NAMES = tuple(p[0] for p in HEARTS_POLICIES)


def _choose_hearts_card(hand, lead_suit, cur_winner, cur_win_rank, play_mode, slough_mode,
                        scores, actor, allow_slough):
    """Select one card from `hand` (list of ints). Fast pure-Python heuristic."""
    if lead_suit < 0:
        # Leading a trick
        if play_mode == 2:  # aggressive: highest rank (prefer non-heart slightly only on tie)
            return max(hand, key=lambda c: (CARD_RANK[c], -CARD_PEN[c], c))
        if play_mode == 1:  # bleed spades (low/mid spades first to pull out S4), else low safe
            spades_safe = [c for c in hand if CARD_SUIT[c] == 2 and c != 14]
            if spades_safe:
                return max(spades_safe, key=lambda c: CARD_RANK[c])
            return min(hand, key=lambda c: (CARD_PEN[c], CARD_RANK[c], c))
        if play_mode == 3:  # void_seek: lead from shortest non-heart suit
            suit_counts = [0, 0, 0, 0]
            for c in hand:
                suit_counts[CARD_SUIT[c]] += 1
            return min(hand, key=lambda c: (CARD_PEN[c] > 0, suit_counts[CARD_SUIT[c]], CARD_RANK[c], c))
        # play_mode == 0 (duck): lowest non-penalty card
        return min(hand, key=lambda c: (CARD_PEN[c], CARD_RANK[c], c))

    # Following suit if possible
    same = [c for c in hand if CARD_SUIT[c] == lead_suit]
    if same:
        if play_mode == 2:  # aggressive: play highest in suit
            return max(same, key=lambda c: CARD_RANK[c])
        # Duck under current winning rank if possible
        under = [c for c in same if CARD_RANK[c] < cur_win_rank]
        if under:
            return max(under, key=lambda c: CARD_RANK[c])
        # Otherwise forced to overtake (or dump S4 if spade lead won't hurt or lowest)
        return min(same, key=lambda c: (CARD_PEN[c], CARD_RANK[c], c))

    # Void in lead suit -> potential slough / targeting!
    non_pen = [c for c in hand if CARD_PEN[c] == 0]
    pen = [c for c in hand if CARD_PEN[c] > 0]
    if not allow_slough:
        # Rule hearts4_notarget: cannot slough penalty if non-penalty exists
        if non_pen:
            return max(non_pen, key=lambda c: (CARD_RANK[c], c))
        return min(pen, key=lambda c: (CARD_PEN[c], CARD_RANK[c], c))

    want_dump = False
    if pen:
        if slough_mode == 0:
            want_dump = True
        elif slough_mode == 1:
            # Target current leader (highest score = least penalty so far among the 3 others)
            others = [(actor + s) % 4 for s in (1, 2, 3)]
            leader = max(others, key=lambda p: (scores[p], -others.index(p)))
            want_dump = (cur_winner == leader)
        elif slough_mode == 2:
            # Target current last place (lowest score among the 3 others)
            others = [(actor + s) % 4 for s in (1, 2, 3)]
            trailer = min(others, key=lambda p: (scores[p], others.index(p)))
            want_dump = (cur_winner == trailer)
        # slough_mode == 3 (never): want_dump stays False

    if want_dump:
        return max(pen, key=lambda c: (CARD_PEN[c], CARD_RANK[c], c))
    if non_pen:
        return max(non_pen, key=lambda c: (CARD_RANK[c], c))
    return min(pen, key=lambda c: (CARD_PEN[c], CARD_RANK[c], c))


def hearts_cell(i, j, reps, seed, mode, n_hands=2):
    """Run `reps` independent 4-player Mini-Hearts matches (each = `n_hands` dealt
    hands so score-based leader/last targeting is active on hand 2+ and tricks 2+)
    for focal policy i vs 3 copies of policy j across all 4 seat rotations.
    mode in ('notarget', 'cheap', 'costly').
    Returns (reps, 4, 4) int16 scores (higher is better = -penalty).
    """
    allow_slough = (mode != "notarget")
    costly = (mode == "costly")
    result = np.empty((reps, 4, 4), dtype=np.int16)
    rng = np.random.default_rng([seed, 41])
    # Pre-generate identical deals across all cells and rotations!
    deck = np.arange(20, dtype=np.int8)
    deals = np.empty((reps, n_hands, 20), dtype=np.int8)
    for r in range(reps):
        for h in range(n_hands):
            deals[r, h] = rng.permutation(deck)

    pi_play, pi_slough = HEARTS_POLICIES[i][1], HEARTS_POLICIES[i][2]
    pj_play, pj_slough = HEARTS_POLICIES[j][1], HEARTS_POLICIES[j][2]

    for r in range(reps):
        for focal in range(4):
            scores = [0, 0, 0, 0]
            plays = [pj_play, pj_play, pj_play, pj_play]
            sloughs = [pj_slough, pj_slough, pj_slough, pj_slough]
            plays[focal] = pi_play
            sloughs[focal] = pi_slough
            for h in range(n_hands):
                d = deals[r, h]
                hands = [d[0:5].tolist(), d[5:10].tolist(), d[10:15].tolist(), d[15:20].tolist()]
                hand_pen = [0, 0, 0, 0]
                slough_cost = [0, 0, 0, 0]
                # Rotate starting leader by hand index (fair across seats)
                leader = h % 4
                for _ in range(5):
                    lead_suit = -1
                    win_seat = leader
                    win_rank = -1
                    trick_pen = 0
                    for step in range(4):
                        seat = (leader + step) % 4
                        card = _choose_hearts_card(
                            hands[seat], lead_suit, win_seat, win_rank,
                            plays[seat], sloughs[seat], scores, seat, allow_slough
                        )
                        hands[seat].remove(card)
                        suit = CARD_SUIT[card]
                        rank = CARD_RANK[card]
                        pen = CARD_PEN[card]
                        if step == 0:
                            lead_suit = suit
                            win_seat = seat
                            win_rank = rank
                        elif suit == lead_suit:
                            if rank > win_rank:
                                win_seat = seat
                                win_rank = rank
                        else:
                            # Off-suit slough of penalty card -> costly variant charges actor d
                            if costly and pen > 0:
                                slough_cost[seat] += pen
                        trick_pen += pen
                    hand_pen[win_seat] += trick_pen
                    leader = win_seat
                # Standard Hearts Shoot-the-Moon: taking all 10 penalty pts -> others take 10
                moon = [s for s in range(4) if hand_pen[s] == 10]
                if moon:
                    shooter = moon[0]
                    for s in range(4):
                        if s != shooter:
                            scores[s] -= 10
                else:
                    for s in range(4):
                        scores[s] -= hand_pen[s]
                for s in range(4):
                    scores[s] -= slough_cost[s]
            result[r, focal] = scores
    return result


H1_GAMES = {
    "cube2_off":        (2, CUBE_NAMES,   0),
    "cube2_on":         (2, CUBE_NAMES,   0),
    "hearts4_notarget": (4, HEARTS_NAMES, 10000),
    "hearts4_cheap":    (4, HEARTS_NAMES, 10000),
    "hearts4_costly":   (4, HEARTS_NAMES, 10000),
}
