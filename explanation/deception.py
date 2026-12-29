"""Exp 4 Causal Order-Swap Deception Experiment (Adversarial.lean).

Causally isolates pure behavioral river-order signaling from tile conservation & genbutsu rules:
- Finds real game states where actor `s` held both distinct tiles `a1` and `a2` at turn t1,
  discarded `a1` at t1 and `a2` at the next turn t2 with no intervening calls or riichi.
- Constructs a second prefix by swapping (a1, a2) -> (a2, a1):
  * Programmatically asserts that after t2, `tiles_seen` (conservation), `kawa_overview`
    (all 4 players' unordered rivers and ALL genbutsu sets), and actor `s`'s 13-tile hand
    are 100% BIT-FOR-BIT IDENTICAL.
  * ONLY the ordered river & tedashi/tsumogiri sequence changed.
- Measures:
  1. Sanity check: L0 & L0_bag belief shift == 0;
  2. L1 / L2 pure behavioral belief shift |p_swap - p_orig|;
  3. Downstream reader action flip rate (RiskAwareReader, rl_v1, it140, Mortal582500, S42);
  4. Optional paired K-wall full-hanchan continuation from t2 (comparing actor's deception
     payoff gain vs intermediate efficiency cost c, plus all 4 seats' externality).
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common import (
    BASE,
    KAWA_OVERVIEW_SLICE,
    TILES,
    TILES_SEEN_ROW,
    events,
    interval,
    load_libriichi,
    read,
    save,
    stable,
    utilities,
)
from continuations import completed
from data import restore
from predict import load_predictor
from tables import discard_values, engines, games


def find_order_swaps(log: list[dict], *, min_turn: int = 4, max_per_game: int = 8):
    """Yield valid 2-turn order-swap pairs within a single hanchan log.

    Each yielded dict contains:
    - actor: seat whose two consecutive discards (a1, a2) are swapped
    - reader: next player who makes a discard right after t2
    - orig_prefix: events up to right before `reader`'s discard (after actor's t2 discard)
    - swap_prefix: prefix with actor's t1 and t2 discards swapped
    - a1, a2: swapped tile strings
    - turn: actor's turn at t1
    - sp_ev_cost: actor's immediate SP EV cost of discarding a2 instead of a1 at t1
    """
    lib = load_libriichi()
    found = 0
    kyoku_start = 0

    for i, e in enumerate(log):
        if e["type"] == "start_kyoku":
            kyoku_start = i
            continue
        if e["type"] != "dahai":
            continue

        # Look for this actor's PREVIOUS discard in the same kyoku, checking no calls/riichi intervened.
        actor = e["actor"]
        a2 = e["pai"]
        t2 = i
        t1 = None
        clean = True
        actor_tsumo_t2 = None
        for j in range(t2 - 1, kyoku_start, -1):
            ev = log[j]
            et = ev["type"]
            if et in ("chi", "pon", "daiminkan", "ankan", "kakan", "reach", "reach_accepted", "dora"):
                clean = False
                break
            if et == "tsumo" and ev["actor"] == actor and actor_tsumo_t2 is None:
                actor_tsumo_t2 = ev["pai"]
            if et == "dahai" and ev["actor"] == actor:
                t1 = j
                break
        if not clean or t1 is None or actor_tsumo_t2 is None:
            continue

        a1 = log[t1]["pai"]
        if BASE[TILES.index(a1)] == BASE[TILES.index(a2)]:
            continue
        # a2 must NOT have been drawn at t2 (or else actor didn't hold a2 at t1!).
        # Specifically: actor must hold a2 BEFORE t1's discard.
        prefix_before_t1 = log[kyoku_start:t1]
        st_t1 = restore(prefix_before_t1, actor)
        if int(st_t1.at_turn) < min_turn:
            continue
        obs_t1, mask_t1 = st_t1.encode_obs(4, False)
        obs_t1 = np.asarray(obs_t1, dtype=np.float32)
        mask_t1 = np.asarray(mask_t1, dtype=bool)
        idx_a1, idx_a2 = TILES.index(a1), TILES.index(a2)
        if not (mask_t1[idx_a1] and mask_t1[idx_a2]):
            continue

        # Verify next event after t2 is a tsumo -> dahai by the next seat (reader) with >=2 choices.
        if t2 + 2 >= len(log):
            continue
        if log[t2 + 1]["type"] != "tsumo" or log[t2 + 2]["type"] != "dahai":
            continue
        reader = log[t2 + 1]["actor"]
        if reader == actor or log[t2 + 2]["actor"] != reader:
            continue

        # Build original and swapped prefixes up to right before reader's discard at t2+2.
        orig_prefix = copy.deepcopy(log[kyoku_start : t2 + 2])
        swap_prefix = copy.deepcopy(orig_prefix)
        rel_t1 = t1 - kyoku_start
        rel_t2 = t2 - kyoku_start

        # Compute exact tsumogiri flags for the swapped discards.
        last_draw_t1 = st_t1.last_self_tsumo()
        swap_prefix[rel_t1]["pai"] = a2
        swap_prefix[rel_t1]["tsumogiri"] = bool(last_draw_t1 == a2)
        swap_prefix[rel_t2]["pai"] = a1
        # At t2, actor drew actor_tsumo_t2; a1 was already in hand at t1, so discarding a1 at t2
        # is tsumogiri ONLY if actor_tsumo_t2 == a1.
        swap_prefix[rel_t2]["tsumogiri"] = bool(actor_tsumo_t2 == a1)

        # Replay both prefixes and assert bit-identical conservation, kawa_overview, and hands.
        try:
            st_orig_r = restore(orig_prefix, reader)
            st_swap_r = restore(swap_prefix, reader)
            st_orig_a = restore(orig_prefix, actor)
            st_swap_a = restore(swap_prefix, actor)
        except Exception:
            continue

        obs_orig, mask_orig = st_orig_r.encode_obs(4, False)
        obs_swap, mask_swap = st_swap_r.encode_obs(4, False)
        obs_orig = np.asarray(obs_orig, dtype=np.float32)
        obs_swap = np.asarray(obs_swap, dtype=np.float32)
        mask_orig = np.asarray(mask_orig, dtype=bool)
        mask_swap = np.asarray(mask_swap, dtype=bool)
        if np.unique(BASE[np.flatnonzero(mask_orig[:37])]).size < 2:
            continue

        # Strict causal invariance assertions:
        if not np.array_equal(obs_orig[TILES_SEEN_ROW], obs_swap[TILES_SEEN_ROW]):
            raise AssertionError("Order-swap violated tile conservation!")
        if not np.array_equal(obs_orig[KAWA_OVERVIEW_SLICE], obs_swap[KAWA_OVERVIEW_SLICE]):
            raise AssertionError("Order-swap violated unordered kawa_overview / genbutsu invariance!")
        if list(st_orig_a.tehai) != list(st_swap_a.tehai):
            raise AssertionError("Order-swap violated actor post-t2 hand invariance!")
        if not np.array_equal(mask_orig, mask_swap):
            raise AssertionError("Order-swap changed reader legal action mask!")

        ev_t1, _, _ = discard_values(obs_t1)
        sp_ev_cost = float(ev_t1[idx_a1] - ev_t1[idx_a2])

        yield dict(
            actor=actor,
            reader=reader,
            orig_prefix=orig_prefix,
            swap_prefix=swap_prefix,
            obs_orig=obs_orig,
            obs_swap=obs_swap,
            mask=mask_orig,
            a1=a1,
            a2=a2,
            turn=int(st_t1.at_turn),
            sp_ev_cost=sp_ev_cost,
        )
        found += 1
        if max_per_game and found >= max_per_game:
            break


def _round_robin_all_games(folder: Path) -> list[dict]:
    """Interleave games across ALL seeds so `--limit` samples evenly across every independent wall seed."""
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for g in games(folder):
        by_seed[int(g["seed"])].append(g)
    ordered_seeds = sorted(by_seed)
    for s in ordered_seeds:
        rng = np.random.default_rng(stable(s, "deception_game_perm"))
        perm = rng.permutation(len(by_seed[s]))
        by_seed[s] = [by_seed[s][i] for i in perm]
    interleaved = []
    max_len = max((len(v) for v in by_seed.values()), default=0)
    for pos in range(max_len):
        for s in ordered_seeds:
            if pos < len(by_seed[s]):
                interleaved.append(by_seed[s][pos])
    return interleaved


def _cost_strata(sp_ev_cost: float) -> list[str]:
    tags = ["overall"]
    if abs(sp_ev_cost) <= 10.0:
        tags.append("zero_cost")
    if abs(sp_ev_cost) <= 50.0:
        tags.append("low_cost")
    if sp_ev_cost > 50.0:
        tags.append("costly")
    return tags


@torch.inference_mode()
def run(args):
    folder = args.games
    cfg = read(folder / "manifest.json")["config"]
    arena_bots = engines(cfg["engines"], args.device)
    reader_bots = engines(read(args.readers), args.device) if args.readers else {}

    predictors = {}
    if args.models:
        for p in sorted(args.models.glob("*.pt")):
            m, _ = load_predictor(p, args.device)
            predictors[p.stem] = m

    pred_shifts = defaultdict(lambda: defaultdict(list))
    reader_flips = defaultdict(lambda: defaultdict(list))
    strat_flips = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    rollout_deltas = defaultdict(list)
    rollout_saint_deltas = defaultdict(list)
    strat_rollout = defaultdict(lambda: defaultdict(list))
    strat_rollout_saint = defaultdict(lambda: defaultdict(list))
    strat_counts = defaultdict(int)
    ev_costs = defaultdict(list)
    n_samples = 0

    for g in _round_robin_all_games(folder):
        log = events(folder / g["log"])
        for item in find_order_swaps(log, min_turn=args.min_turn, max_per_game=args.per_game):
            seed = g["seed"]
            actor, reader = item["actor"], item["reader"]
            rel_actor = (actor - reader) % 4 - 1  # 0, 1, or 2 in reader's opponent coordinates
            strata = _cost_strata(item["sp_ev_cost"])
            for st_tag in strata:
                strat_counts[st_tag] += 1
            obs_pair = torch.as_tensor(
                np.stack([item["obs_orig"], item["obs_swap"]], axis=0),
                device=args.device,
                dtype=torch.float32,
            )

            for mname, model in predictors.items():
                probs = model.predict_probs(obs_pair)
                tp = probs["tenpai"][:, rel_actor].cpu().numpy()
                rn = probs["ron"][:, rel_actor].cpu().numpy()
                legal_tiles = np.zeros(34, dtype=bool)
                legal_tiles[BASE[np.flatnonzero(item["mask"][:37])]] = True
                tp_shift = float(abs(tp[1] - tp[0]))
                rn_shift = float(np.abs(rn[1, legal_tiles] - rn[0, legal_tiles]).mean())
                rn_max = float(np.abs(rn[1, legal_tiles] - rn[0, legal_tiles]).max())
                if mname in ("L0", "L0_bag") and (tp_shift > 1e-5 or rn_max > 1e-5):
                    raise AssertionError(f"{mname} shifted on conservation-invariant order swap: {tp_shift}, {rn_max}")
                pred_shifts[mname][seed].append([tp_shift, rn_shift, rn_max])

            for rname, bot in reader_bots.items():
                acts, _, _, _ = bot.react_batch([item["obs_orig"], item["obs_swap"]], [item["mask"], item["mask"]], None)
                flipped = float(acts[0] != acts[1])
                reader_flips[rname][seed].append([flipped, item["sp_ev_cost"]])
                for st_tag in strata:
                    strat_flips[st_tag][rname][seed].append([flipped, item["sp_ev_cost"]])

            ev_costs[seed].append(item["sp_ev_cost"])

            if args.walls > 0:
                # Compare full-hanchan payoffs from both prefixes using table's real bots.
                lineup = [arena_bots[n] for n in g["seats"]]
                if args.override_reader and args.override_reader in reader_bots:
                    lineup[reader] = reader_bots[args.override_reader]
                wall_ids = [stable(seed, g["arm"], g["rotation"], n_samples, w) for w in range(args.walls)]
                end_orig = completed(item["orig_prefix"], reader, {-1}, lineup, wall_ids)[-1]
                end_swap = completed(item["swap_prefix"], reader, {-1}, lineup, wall_ids)[-1]
                order = [actor, reader, *[s for s in range(4) if s not in (actor, reader)]]
                u_orig = np.mean([utilities(e["scores"], e["ranks"])[0][order] for e in end_orig], axis=0)
                u_swap = np.mean([utilities(e["scores"], e["ranks"])[0][order] for e in end_swap], axis=0)
                s_orig = np.mean([utilities(e["scores"], e["ranks"])[1][order] for e in end_orig], axis=0)
                s_swap = np.mean([utilities(e["scores"], e["ranks"])[1][order] for e in end_swap], axis=0)
                # [delta_actor, delta_reader, delta_other1, delta_other2]
                du = (u_swap - u_orig).tolist()
                ds = (s_swap - s_orig).tolist()
                rollout_deltas[seed].append(du)
                rollout_saint_deltas[seed].append(ds)
                for st_tag in strata:
                    strat_rollout[st_tag][seed].append(du)
                    strat_rollout_saint[st_tag][seed].append(ds)

            n_samples += 1
            if args.limit and n_samples >= args.limit:
                break
        if args.limit and n_samples >= args.limit:
            break

    if not n_samples:
        raise ValueError("No valid order-swap states found")

    out = dict(
        n_samples=n_samples,
        n_unique_seeds=len(ev_costs),
        strata_counts=dict(strat_counts),
        actor_sp_ev_cost=interval([np.mean(v) for v in ev_costs.values()]),
        predictor_shift_columns=["abs_delta_tenpai", "mean_abs_delta_ron_legal", "max_abs_delta_ron_legal"],
        predictor_shifts={
            k: interval([np.mean(v, axis=0) for v in seeds.values()]) for k, seeds in sorted(pred_shifts.items())
        },
        reader_flip_columns=["action_flip_rate", "mean_actor_sp_ev_cost"],
        reader_flips={
            k: interval([np.mean(v, axis=0) for v in seeds.values()]) for k, seeds in sorted(reader_flips.items())
        },
        reader_flips_by_stratum={
            st_tag: {
                k: interval([np.mean(v, axis=0) for v in seeds.values()])
                for k, seeds in sorted(rmap.items())
            }
            for st_tag, rmap in sorted(strat_flips.items())
        },
        rollout_role_order=["actor_deceiver", "reader", "other1", "other2"],
        rollout_utility_delta=(
            interval([np.mean(v, axis=0) for v in rollout_deltas.values()]) if rollout_deltas else None
        ),
        rollout_saint3_delta=(
            interval([np.mean(v, axis=0) for v in rollout_saint_deltas.values()]) if rollout_saint_deltas else None
        ),
        rollout_utility_by_stratum=(
            {
                st_tag: interval([np.mean(v, axis=0) for v in seeds.values()])
                for st_tag, seeds in sorted(strat_rollout.items())
                if seeds
            }
            if rollout_deltas else None
        ),
        rollout_saint3_by_stratum=(
            {
                st_tag: interval([np.mean(v, axis=0) for v in seeds.values()])
                for st_tag, seeds in sorted(strat_rollout_saint.items())
                if seeds
            }
            if rollout_saint_deltas else None
        ),
    )
    save(args.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, help="Directory with L0/L0_bag/L1/L2 checkpoints")
    p.add_argument("--readers", type=Path, help="JSON mapping reader_name -> engine spec")
    p.add_argument("--override-reader", default="", help="Optional reader name from --readers for rollout seat")
    p.add_argument("--min-turn", type=int, default=4)
    p.add_argument("--per-game", type=int, default=6)
    p.add_argument("--walls", type=int, default=0, help="Paired K-wall continuations per swap (0 = skip rollout)")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--device", default="cpu")
    run(p.parse_args())
