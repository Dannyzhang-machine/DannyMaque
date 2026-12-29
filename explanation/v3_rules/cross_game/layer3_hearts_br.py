"""Mini-Hearts slough costs, held-out best responses, and kingmaker injection."""
import argparse
from itertools import combinations, product
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

# Each process simulates independently. Keep BLAS from oversubscribing the pool.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

sys.dont_write_bytecode = True
from h1_games import CARD_PEN, CARD_RANK, CARD_SUIT, HEARTS_POLICIES
from h1_games import hearts_cell as legacy_cell
from protocol import KS, dispersion, focal_values, observed, probit
from shared_stats import calculate, interaction, load_common, paired_boot

SEED_FIXED = 20261206
SEED_TRAIN = 20261207
SEED_TEST = 20261208
LAM_GRID = (0., .25, .5, .75, 1., 1.25, 1.5, 2., 3.)
MODES = ("dump_any", "dump_leader", "dump_last", "never")
SUIT = np.array(CARD_SUIT, dtype=np.int8)
RANK = np.array(CARD_RANK, dtype=np.int8)
PEN = np.array(CARD_PEN, dtype=np.int8)
BITS = 1 << np.arange(20, dtype=np.int32)
SCORE_TOL = 1e-12
OPP_OFFSETS = np.arange(1, 4)
PAIR_I, PAIR_J = np.triu_indices(3, 1)


def generate_deals(seed, reps, n_hands=2):
    """Keep the same deal stream as the reference engine."""
    rng = np.random.default_rng([seed, 41])
    deck = np.arange(20, dtype=np.int8)
    deals = np.empty((reps, n_hands, 20), dtype=np.int8)
    for r in range(reps):
        for h in range(n_hands):
            deals[r, h] = rng.permutation(deck)
    return deals


class CardTables:
    """Bitmask card lookups for the reference engine's deterministic choices."""

    def __init__(self):
        cards = range(20)
        masks = np.array([sum(1 << c for c in hand)
                          for size in range(1, 6) for hand in combinations(cards, size)],
                         dtype=np.int32)
        self.index = np.zeros(1 << 20, dtype=np.int16)
        self.index[masks] = np.arange(len(masks))
        present = (masks[:, None] & BITS) != 0
        suits = present.reshape(-1, 4, 5).sum(axis=-1)[:, SUIT]

        def choose(priority):
            return np.where(present, priority, 32767).argmin(axis=1).astype(np.int8)

        # Encode the same lexicographic preferences as _choose_hearts_card.
        safe = PEN.astype(np.int16) * 128 + RANK * 20 + np.arange(20)
        high = RANK * 20 + np.arange(20)
        bleed = np.where((SUIT == 2) & (PEN == 0), -1 - RANK, safe)
        moon = -RANK.astype(np.int16) * 128 + PEN * 20 - np.arange(20)
        short = (PEN > 0) * 1024 + suits * 128 + high
        self.lead = np.stack([choose(priority) for priority in (safe, bleed, moon, short)])
        self.void_safe = choose(np.where(PEN == 0, -1024 - high, safe))
        self.void_dump = choose(np.where(PEN > 0, -1024 - safe, -high))
        self.follow = np.full((2, 4, 5, 32), -1, dtype=np.int8)
        for suit, win, subset in product(range(4), range(5), range(1, 32)):
            same = [suit * 5 + rank for rank in range(5) if subset & (1 << rank)]
            under = [c for c in same if RANK[c] < win]
            self.follow[0, suit, win, subset] = under[-1] if under else min(same, key=safe.__getitem__)
            self.follow[1, suit, win, subset] = same[-1]


class Deals:
    """Precompute the initial hand masks once per seed, size, and rotation."""

    def __init__(self, cards):
        self.reps, self.n_hands = cards.shape[:2]
        masks = BITS[cards].reshape(self.reps, self.n_hands, 4, 5).sum(axis=-1, dtype=np.int32)
        self.hands = np.repeat(masks.transpose(1, 0, 2), 4, axis=1)
        self.lanes = np.arange(self.reps * 4)
        self.focal = self.lanes % 4
        self.opponents = (self.focal[:, None] + OPP_OFFSETS) % 4


def hearts_cell(pi, pj, deals, tables, lam, mode="target", diagnostics=True):
    """Seat-balanced scores and targeting diagnostics for two arbitrary styles."""
    if mode not in ("target", "notarget") or not np.isfinite(lam) or lam < 0:
        raise ValueError("Expected target/notarget mode and a finite nonnegative cost.")
    allow = mode != "notarget"
    if not allow:
        lam = 0.
    _, pi_play, pi_slough = pi
    _, pj_play, pj_slough = pj
    lanes, focal = deals.lanes, deals.focal
    seats = np.arange(4)
    plays = np.where(seats == focal[:, None], pi_play, pj_play)
    aggressive = (plays == 2).astype(np.int8)
    sloughs = np.where(seats == focal[:, None], pi_slough, pj_slough)
    scores = np.zeros((len(lanes), 4), dtype=np.float64)
    total_penalty = np.zeros_like(scores, dtype=np.int32)
    total_slough = np.zeros_like(total_penalty) if lam else None
    eligible = dumped = flipped = 0
    for h, initial in enumerate(deals.hands):
        hands = initial.copy()
        hand_pen = np.zeros_like(scores, dtype=np.int16)
        slough_cost = np.zeros_like(scores, dtype=np.int16) if lam else None
        leader = np.full(len(lanes), h % 4, dtype=np.intp)
        for _ in range(5):
            mask = hands[lanes, leader]
            card = tables.lead[plays[lanes, leader], tables.index[mask]]
            hands[lanes, leader] = mask ^ BITS[card]
            suit = SUIT[card]
            winner, win_rank = leader, RANK[card]
            trick_pen = PEN[card]
            for step in (1, 2, 3):
                actor = (leader + step) % 4
                mask = hands[lanes, actor]
                subset = (mask >> (5 * suit)) & 31
                card = tables.follow[aggressive[lanes, actor], suit, win_rank, subset]
                void = np.flatnonzero(subset == 0)
                if void.size:
                    hand_index = tables.index[mask[void]]
                    safe = tables.void_safe[hand_index]
                    dump = tables.void_dump[hand_index]
                    modes = sloughs[void, actor[void]]
                    want = (modes == 0) & allow
                    target = np.flatnonzero(allow & ((modes == 1) | (modes == 2)))
                    if target.size:
                        rows = void[target]
                        others = (actor[rows, None] + OPP_OFFSETS) % 4
                        values = scores[rows[:, None], others]
                        top, bottom = values.argmax(axis=1), values.argmin(axis=1)
                        row_idx = np.arange(len(rows))
                        leader_mode = modes[target] == 1
                        chosen = np.where(leader_mode, top, bottom)
                        want[target] = others[row_idx, chosen] == winner[rows]
                        if diagnostics:
                            probe = ((actor[rows] == focal[rows]) & (PEN[safe[target]] == 0)
                                     & (PEN[dump[target]] > 0))
                            if probe.any():
                                swapped = values[probe].copy()
                                q = np.arange(len(swapped))
                                hi, lo = top[probe], bottom[probe]
                                swapped[q, hi], swapped[q, lo] = swapped[q, lo], swapped[q, hi]
                                choice = np.where(leader_mode[probe], swapped.argmax(axis=1),
                                                  swapped.argmin(axis=1))
                                changed = others[probe, choice] == winner[rows[probe]]
                                flipped += int(np.count_nonzero(changed != want[target[probe]]))
                    card[void] = np.where(want, dump, safe)
                    if lam:
                        slough_cost[void, actor[void]] += PEN[card[void]]
                    if diagnostics:
                        opportunity = ((actor[void] == focal[void]) & (PEN[safe] == 0)
                                       & (PEN[dump] > 0))
                        eligible += int(np.count_nonzero(opportunity))
                        dumped += int(np.count_nonzero(opportunity & want))
                hands[lanes, actor] = mask ^ BITS[card]
                trick_pen += PEN[card]
                overtake = (subset != 0) & (RANK[card] > win_rank)
                winner = np.where(overtake, actor, winner)
                win_rank = np.where(overtake, RANK[card], win_rank)
            hand_pen[lanes, winner] += trick_pen
            leader = winner
        moon = hand_pen == 10
        total_penalty += np.where(moon.any(axis=1, keepdims=True), 10 * ~moon, hand_pen)
        # Recompute from counts so equal score components round identically.
        scores[:] = -total_penalty
        if lam:
            total_slough += slough_cost
            scores -= lam * total_slough

    result = scores.reshape(deals.reps, 4, 4)
    if not diagnostics:
        return result, None
    other_scores = scores[lanes[:, None], deals.opponents]
    # Absolute distance is symmetric, so both pair orderings have the same mean.
    close = np.abs(other_scores[:, PAIR_I] - other_scores[:, PAIR_J]) <= 5
    return result, dict(eligible=eligible, dumps=dumped, score_flips=flipped,
                        alpha_slough=dumped / eligible if eligible else 0.,
                        alpha_score_dep=flipped / eligible if eligible else 0.,
                        p_flip_est=float(close.mean()))


def run_checks(tables):
    deals = Deals(generate_deals(SEED_FIXED, 50))
    for lam, mode, legacy in ((0., "target", "cheap"), (1., "target", "costly"),
                              (0., "notarget", "notarget")):
        for i, j in ((1, 4), (2, 7), (3, 6), (5, 0)):
            scores, diag = hearts_cell(HEARTS_POLICIES[i], HEARTS_POLICIES[j], deals, tables, lam, mode)
            np.testing.assert_array_equal(scores, legacy_cell(i, j, 50, SEED_FIXED, legacy))
            assert scores.dtype == np.float64 and np.all(scores.sum(-1) <= -20)
            assert 0 <= diag["score_flips"] <= diag["eligible"]
            assert 0 <= diag["dumps"] <= diag["eligible"]
            if mode == "notarget":
                assert diag["dumps"] == diag["score_flips"] == 0
            if i == 1:
                assert diag["score_flips"] == 0
                if mode == "target":
                    assert diag["dumps"] == diag["eligible"] > 0
    # The diagonal includes all four rotations of the identical-policy match.
    scores, _ = hearts_cell(HEARTS_POLICIES[2], HEARTS_POLICIES[2], deals, tables, .5)
    for value in focal_values(scores):
        np.testing.assert_allclose(value.mean(axis=1), 0, rtol=0, atol=SCORE_TOL)
    print("Hearts reference, targeting and diagonal checks passed.", flush=True)


def strategic(matrix):
    assert np.all(np.diag(matrix) == 0)
    differences = matrix[:, None, :] - matrix[None, :, :]
    eps_max = float(np.ptp(differences, axis=-1).max())
    best = matrix.argmax(axis=0)
    regret = matrix.max(axis=0)[None, :] - matrix[best, :]
    g_max = float(regret.max())
    assert 0 <= g_max <= eps_max + SCORE_TOL
    return dict(eps_max=eps_max, G_max=g_max,
                G_mean=float(regret[~np.eye(len(matrix), dtype=bool)].mean()))


def init_worker(training, fixed, test, tables):
    global WORKER_DEALS, WORKER_TABLES
    WORKER_DEALS = {SEED_TRAIN: training, SEED_FIXED: fixed, SEED_TEST: test}
    WORKER_TABLES = tables


def worker(job):
    seed, lam, mode, a, b = job
    diagnostics = seed != SEED_TRAIN
    scores, targeting = hearts_cell(("", *a), ("", *b), WORKER_DEALS[seed], WORKER_TABLES,
                                    lam, mode, diagnostics)
    if not diagnostics:
        return tuple(float(v.mean()) for v in focal_values(scores))
    return (*observed({"scores": scores}), targeting)


class Cells:
    """Cache cells by behavior. Named seats can share an identical policy."""

    def __init__(self, executor):
        self.executor = executor
        self.cache = {}

    def fill(self, keys):
        missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
        if missing:
            self.cache.update(zip(missing, self.executor.map(worker, missing)))

    @staticmethod
    def key(seed, lam, mode, a, b):
        if mode == "notarget":
            a, b = (a[0], 3), (b[0], 3)
        return seed, lam, mode, a, b

    def pool(self, policies, seed, lam, mode):
        params = [p[1:] for p in policies]
        keys = [self.key(seed, lam, mode, a, b) for a, b in product(params, repeat=2)]
        self.fill(keys)
        return [self.cache[key] for key in keys]

    def responses(self, policy, opponents, lam, mode, objective):
        keys = [self.key(SEED_TRAIN, lam, mode, (policy[1], slough), p[1:])
                for slough, p in product(range(4), opponents)]
        self.fill(keys)
        values = np.array([self.cache[key][objective] for key in keys])
        return values.reshape(4, len(opponents)).mean(axis=1)


def solve(cells, lam, mode, adaptive, objective, max_rounds):
    pool = list(HEARTS_POLICIES)
    seen = {tuple(pool)}
    history = []
    status = "round_limit"
    for round_no in range(1, max_rounds + 1):
        previous = tuple(pool)
        for i in adaptive:
            policy = pool[i]
            scores = cells.responses(policy, [p for j, p in enumerate(pool) if j != i],
                                     lam, mode, objective)
            best = float(scores.max())
            slough = policy[2]
            if scores[slough] < best - SCORE_TOL:
                slough = int(np.flatnonzero(scores >= best - SCORE_TOL)[0])
            pool[i] = (*policy[:2], slough)
            history.append(dict(round=round_no, policy=policy[0], slough_mode=slough,
                                candidate_values=scores.tolist()))
        if tuple(pool) == previous:
            status = "fixed_point"
            break
        if tuple(pool) in seen:
            status = "cycle"
            break
        seen.add(tuple(pool))
    return pool, dict(status=status, converged=status == "fixed_point",
                      rounds=round_no, history=history, seed=SEED_TRAIN)


def evaluate(cells, policies, lam, mode, seed, common, bootstrap):
    records = cells.pool(policies, seed, lam, mode)
    n = len(policies)
    rank, raw, moments, dials, diagnostics = zip(*records)
    rank = np.asarray(rank).reshape(n, n, -1)
    raw = np.asarray(raw).reshape(n, n, -1)
    for values in (rank, raw):
        diagonal = values[np.arange(n), np.arange(n)]
        assert np.max(np.abs(diagonal)) <= SCORE_TOL
        diagonal_indices = np.arange(n)
        values[diagonal_indices, diagonal_indices] = 0
    moments = np.asarray(moments).reshape(n, n, 2)
    boots = paired_boot(common, rank, raw, bootstrap)
    result = dict(policies=policies, lam=lam, mode=mode, seed=seed, reps=rank.shape[-1],
                  slough_mode_counts={name: sum(p[2] == i for p in policies)
                                      for i, name in enumerate(MODES)})
    for i, (label, values) in enumerate((("rank", rank), ("raw", raw))):
        matrix = values.mean(axis=-1)
        sigma, noise = dispersion(matrix, moments[..., i])
        stats = calculate(common, matrix, boots[i], sigma)
        result[label] = dict(matrix=matrix.tolist(), sigma_single=sigma, noise_share=noise,
                             ratings=dict(zip((p[0] for p in policies), stats["rating"])),
                             **stats, **strategic(matrix))
    result["targeting"] = {}
    for field in ("eligible", "dumps", "score_flips", "alpha_slough", "alpha_score_dep", "p_flip_est"):
        data = np.array([d[field] for d in diagnostics]).reshape(n, n)
        result["targeting"][field] = data.tolist()
        if field.startswith("alpha") or field == "p_flip_est":
            result["targeting"][f"mean_{field}"] = float(data.mean())
    result["dial"] = {}
    for k in KS:
        if k not in dials[0]:
            continue
        data = np.array([d[k] for d in dials]).reshape(n, n, 2)
        matrix, second = data[..., 0], data[..., 1]
        _, noise = dispersion(matrix, second)
        result["dial"][k] = dict(linear=interaction(common, matrix),
                                 probit=interaction(common, probit(matrix, 4)),
                                 noise_share=noise, groups=rank.shape[-1] // k)
    return result


def run_experiments(cells, common, args):
    results = {"fixed": {}, "anchored_br": {}, "full_br": {}, "kingmaker": {}}
    self_interested_by_lam = {}
    for mode, lam in [("notarget", 0.), *(("target", lam) for lam in LAM_GRID)]:
        label = "notarget" if mode == "notarget" else f"lambda={lam:g}"
        results["fixed"][label] = evaluate(cells, HEARTS_POLICIES, lam, mode,
                                            SEED_FIXED, common, args.bootstrap)
        if mode == "notarget":
            continue
        objective = ("rank", "raw").index(args.objective)
        for experiment, adaptive in (("anchored_br", range(1, 7)), ("full_br", range(8))):
            pool, optimization = solve(cells, lam, mode, adaptive, objective,
                                       args.max_rounds)
            row = evaluate(cells, pool, lam, mode, SEED_TEST, common, args.bootstrap)
            row["optimization"] = optimization
            results[experiment][label] = row
            if lam in (1., 2.) and experiment == "full_br":
                self_interested_by_lam[lam] = row
    boundary = results["kingmaker"]
    for km_lam in (1., 2.):
        si_row = self_interested_by_lam[km_lam]
        pool = si_row["policies"]
        tag = f"lam{km_lam:g}"
        boundary[f"{tag}_notarget"] = evaluate(cells, pool, 0., "notarget", SEED_TEST, common, args.bootstrap)
        boundary[f"{tag}_self_interested"] = si_row
        for kingmaker in (("kingmaker_leader", 0, 1), ("duck_dump", 0, 0)):
            named_pool = [(f"{p[0]}_base", *p[1:]) if p[0] == kingmaker[0] else p for p in pool]
            boundary[f"{tag}_{kingmaker[0]}"] = evaluate(cells, [*named_pool, kingmaker], km_lam, "target",
                                                         SEED_TEST, common, args.bootstrap)
    return results


def markdown(results, args):
    lines = [
        "# Mini-Hearts slough costs and best responses", "",
        f"Fixed pool seed {SEED_FIXED}. Best-response objective {args.objective}, training seed "
        f"{SEED_TRAIN} ({args.train_reps} deals), evaluation seed {SEED_TEST} ({args.reps} deals).",
        "Each deal is shared across matchup cells and all seat rotations.",
        "The kingmaker rows add one ninth policy to the full lambda=1 pool.",
        "Targeting rates average per-cell fractions over all ordered policy cells.",
        "Cost and trick penalties enter the cumulative score at the hand boundary.",
        "The shared interaction estimator divides residual energy by centered payoff energy.",
        "An overall shift in directed payoffs can therefore yield a share above one.", "",
        "| Experiment | Rule or pool | Solver status | Modes 0/1/2/3 | Interaction | Kappa RMS | Kappa max | Hodge | Eps max | G max | G mean | Alpha slough | Alpha score dep | P flip est | Probit dial |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    fields = ("interaction_share", "kappa_rms", "kappa_max", "hodge_cycle_share", "eps_max", "G_max", "G_mean")
    for experiment, rows in results.items():
        for label, row in rows.items():
            stats = row["rank"]
            fmt = [f"{stats[f]:.5g}" for f in fields]
            targeting = row["targeting"]
            fmt.extend(f"{targeting[f'mean_{f}']:.5g}" for f in ("alpha_slough", "alpha_score_dep", "p_flip_est"))
            modes = "/".join(str(n) for n in row["slough_mode_counts"].values())
            status = row.get("optimization", {}).get("status", "—")
            dial = " / ".join(f"{d['probit']:.5g}" for d in row["dial"].values())
            lines.append("| " + " | ".join([experiment, label, status, modes, *fmt, dial]) + " |")
    lines.extend(["", "## Fixed-pool rank ratings", "",
                  "| Rule | " + " | ".join(p[0] for p in HEARTS_POLICIES) + " |",
                  "|---|" + "---:|" * len(HEARTS_POLICIES)])
    for label, row in results["fixed"].items():
        ratings = " | ".join(f"{v:.5g}" for v in row["rank"]["ratings"].values())
        lines.append(f"| {label} | {ratings} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=5000)
    parser.add_argument("--train-reps", type=int, default=2000)
    parser.add_argument("--procs", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--max-rounds", type=int, default=20)
    parser.add_argument("--objective", choices=("rank", "raw"), default="rank")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.smoke:
        args.reps, args.train_reps, args.bootstrap, args.procs = 200, 150, 200, 4
    if min(args.reps, args.train_reps, args.bootstrap, args.procs, args.max_rounds) < 1:
        parser.error("Replications, process count, bootstrap count, and rounds must be positive.")
    start = time.perf_counter()
    common = load_common()
    if common is None:
        raise RuntimeError("The shared common.kappa estimator is required.")
    tables = CardTables()
    run_checks(tables)
    training = Deals(generate_deals(SEED_TRAIN, args.train_reps))
    fixed = Deals(generate_deals(SEED_FIXED, args.reps))
    test = Deals(generate_deals(SEED_TEST, args.reps))
    with mp.Pool(args.procs, initializer=init_worker, initargs=(training, fixed, test, tables)) as pool:
        results = run_experiments(Cells(pool), common, args)
    elapsed = time.perf_counter() - start
    report = dict(reps=args.reps, train_reps=args.train_reps, bootstrap=args.bootstrap,
                  procs=args.procs, smoke=args.smoke, objective=args.objective, max_rounds=args.max_rounds,
                  elapsed_seconds=elapsed, results=results)
    args.report.mkdir(parents=True, exist_ok=True)
    (args.report / "hearts_br_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.report / "hearts_br_README.md").write_text(markdown(results, args), encoding="utf-8")
    print(f"Hearts experiments and regret checks passed in {elapsed:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
