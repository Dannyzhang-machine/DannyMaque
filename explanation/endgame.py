"""Exact finite Bayesian endgame verifier using REAL policy discard likelihoods.

Replaces synthetic suit-reveal toys with genuine opponent discard inference:
1. Extract real late-game opponent discards from logs.
2. Construct a finite hidden-hand support (true opponent hand + valid unseen-tile mutations
   that keep the observed discard legal).
3. Query two real frozen policies (type A vs type B) for their actual action probabilities
   L_t(h) = pi_t(discard | h, public_history).
4. Compute exact posterior divergence, identity nats, Value of Information (VoI), and exact
   TV upper bound (Prediction.lean + DecisionGame.lean: voiBoundedByTV).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from common import BASE, TILES, events, save
from data import observations, restore
from information import identity_value
from tables import discard_values, engines, games


def _policy_discard_probs(engine, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return softmax probability vector over 46 actions for a real frozen engine."""
    actions, qs, _, _ = engine.react_batch([obs], [mask], None)
    q = np.asarray(qs[0], dtype=np.float64)
    legal = np.asarray(mask, dtype=bool)
    if not legal.any():
        return np.zeros(46, dtype=np.float64)
    if np.all(q[legal] == 0):
        # Deterministic engine without Q-logits (e.g., pure sp): put 0.90 on chosen action, 0.10 smoothed.
        probs = np.zeros(46, dtype=np.float64)
        n_leg = int(legal.sum())
        if n_leg == 1:
            probs[actions[0]] = 1.0
        else:
            probs[legal] = 0.10 / (n_leg - 1)
            probs[actions[0]] = 0.90
        return probs
    logits = np.where(legal, q, -1e9)
    logits -= logits.max()
    ex = np.where(legal, np.exp(logits), 0.0)
    return ex / ex.sum()


def _candidate_hands(prefix: list[dict], target: int, discard_tile: str, max_hands: int, rng: np.random.Generator):
    """Build finite support of candidate hidden hands for `target` consistent with visible tiles.

    Each candidate is represented by a modified start_kyoku/tsumo prefix where `target` holds
    a valid 14-tile hand containing `discard_tile` while keeping all public events identical.
    """
    st = restore(prefix, target)
    true_tehai = list(st.tehai)
    # Count tiles visible to the observer + target's hand to find available unseen swap tiles.
    obs_seen = np.zeros(34, dtype=int)
    for e in prefix:
        t = e["type"]
        if t in ("start_kyoku", "dora"):
            obs_seen[BASE[TILES.index(e["dora_marker"])]] += 1
        elif t == "dahai":
            obs_seen[BASE[TILES.index(e["pai"])]] += 1
        elif t in ("chi", "pon", "daiminkan", "ankan"):
            for c in e["consumed"]:
                obs_seen[BASE[TILES.index(c)]] += 1
        elif t == "kakan":
            obs_seen[BASE[TILES.index(e["pai"])]] += 1

    unseen = np.maximum(0, 4 - obs_seen - np.asarray(true_tehai, dtype=int))
    pool_tiles = np.flatnonzero(unseen > 0)
    if len(pool_tiles) == 0:
        return []

    # Candidate 0 is the true prefix; other candidates swap target's last drawn tile (if it != discard_tile)
    # or an initial non-discarded tile in start_kyoku.
    hands = [prefix]
    start = prefix[0]
    init_hand = list(start["tehais"][target])
    # Tiles in init_hand that were NOT already discarded/consumed by target in prefix.
    used_counts = np.zeros(34, dtype=int)
    for e in prefix[1:]:
        if e.get("actor") == target:
            if e["type"] == "dahai":
                used_counts[BASE[TILES.index(e["pai"])]] += 1
            elif e["type"] in ("chi", "pon", "daiminkan", "ankan"):
                for c in e["consumed"]:
                    used_counts[BASE[TILES.index(c)]] += 1
            elif e["type"] == "kakan":
                used_counts[BASE[TILES.index(e["pai"])]] += 1
    used_counts[BASE[TILES.index(discard_tile)]] += 1  # Keep observed discard legal!

    swappable_slots = []
    rem_used = used_counts.copy()
    for pos, tile_str in enumerate(init_hand):
        bt = int(BASE[TILES.index(tile_str)])
        if rem_used[bt] > 0:
            rem_used[bt] -= 1
        else:
            swappable_slots.append(pos)

    if not swappable_slots:
        return hands

    tried = set()
    for _ in range(max_hands * 6):
        if len(hands) >= max_hands:
            break
        pos = int(rng.choice(swappable_slots))
        rep = int(rng.choice(pool_tiles))
        if BASE[TILES.index(init_hand[pos])] == rep:
            continue
        sig = (pos, rep)
        if sig in tried:
            continue
        tried.add(sig)
        mod_prefix = copy.deepcopy(prefix)
        mod_prefix[0]["tehais"][target][pos] = TILES[rep]
        try:
            test_st = restore(mod_prefix, target)
            _, m = test_st.encode_obs(4, False)
            if m[TILES.index(discard_tile)]:
                hands.append(mod_prefix)
        except Exception:
            continue
    return hands


def evaluate_state(prefix: list[dict], target: int, discard_event: dict, tsumo_event: dict, focal_seat: int,
                   pol_a, pol_b, *, max_hands: int = 8, deal_in_loss: float = 8000.0,
                   rng: np.random.Generator | None = None) -> dict | None:
    """Compute exact Bayesian identity value on one real opponent discard."""
    rng = rng or np.random.default_rng(0)
    pai = discard_event["pai"]
    act_idx = TILES.index(pai)
    cands = _candidate_hands(prefix, target, pai, max_hands=max_hands, rng=rng)
    if len(cands) < 2:
        return None

    # Compute real likelihoods L_a(h), L_b(h) and post-discard waits for each candidate hand.
    mass = np.zeros((2, len(cands)), dtype=np.float64)
    waits_after = []
    for m, mod_prefix in enumerate(cands):
        st = restore(mod_prefix, target)
        obs, mask = st.encode_obs(4, False)
        obs_arr, mask_arr = np.asarray(obs, dtype=np.float32), np.asarray(mask, dtype=bool)
        if not mask_arr[act_idx]:
            return None
        pa = _policy_discard_probs(pol_a, obs_arr, mask_arr)[act_idx]
        pb = _policy_discard_probs(pol_b, obs_arr, mask_arr)[act_idx]
        # Floor tiny numerical zeros to keep joint support valid for ratio checks.
        mass[0, m] = max(float(pa), 1e-6)
        mass[1, m] = max(float(pb), 1e-6)
        st.update(json.dumps(discard_event))
        waits_after.append(np.asarray(list(st.waits), dtype=bool) & (not st.at_furiten))

    # Focal player's legal discards & SP EV right after opponent's discard and focal's draw.
    post_prefix = prefix + [discard_event, tsumo_event]
    focal_st = restore(post_prefix, focal_seat)
    focal_obs, focal_mask = focal_st.encode_obs(4, False)
    focal_obs = np.asarray(focal_obs, dtype=np.float32)
    focal_mask = np.asarray(focal_mask, dtype=bool)
    legal = np.flatnonzero(focal_mask[:37])
    if len(legal) < 2:
        return None
    ev, _, _ = discard_values(focal_obs)

    # Payoff matrix [n_hands, n_actions]: EV(a) - deal_in_loss * I(hand_m rons a)
    payoff = np.zeros((len(cands), len(legal)), dtype=np.float64)
    for m, w in enumerate(waits_after):
        for j, a in enumerate(legal):
            payoff[m, j] = float(ev[a]) - (deal_in_loss if w[BASE[a]] else 0.0)

    res = identity_value(mass, payoff)
    if res["value_gain"] > res["tv_bound"] + 1e-9:
        raise ArithmeticError(f"TV upper bound violated: {res['value_gain']} > {res['tv_bound']}")
    res.update(
        n_hands=len(cands),
        n_actions=len(legal),
        discard=pai,
        action_flipped=bool(len(set(res["type_actions"])) > 1),
        likelihoods=mass.tolist(),
    )
    return res


def run(args):
    bots = engines({"a": args.policy_a, "b": args.policy_b}, args.device)
    rng = np.random.default_rng(args.seed)
    results = []

    for g in games(args.games):
        log = events(args.games / g["log"])
        for idx, prefix, states, actor, obs, mask in observations(log):
            if int(states[actor].at_turn) < args.min_turn:
                continue
            if np.unique(BASE[np.flatnonzero(mask[:37])]).size < 2:
                continue
            # Check if next event after actor's discard gives focal seat (next player) a discard turn.
            if idx + 2 >= len(log):
                continue
            nxt = log[idx + 1]
            if nxt["type"] != "tsumo":
                continue
            focal_seat = nxt["actor"]
            if focal_seat == actor:
                continue
            rec = evaluate_state(
                prefix, actor, log[idx], nxt, focal_seat,
                bots["a"], bots["b"],
                max_hands=args.max_hands,
                deal_in_loss=args.deal_in_loss,
                rng=rng,
            )
            if rec is None:
                continue
            rec.update(seed=g["seed"], log=g["log"], index=idx, target=actor, focal_seat=focal_seat)
            results.append(rec)
            if len(results) >= args.limit:
                break
        if len(results) >= args.limit:
            break

    if not results:
        raise ValueError("No eligible real-policy endgame states found")

    summary = dict(
        policy_a=args.policy_a,
        policy_b=args.policy_b,
        n_states=len(results),
        mean_identity_nats=float(np.mean([r["identity_nats"] for r in results])),
        mean_value_gain=float(np.mean([r["value_gain"] for r in results])),
        mean_tv_bound=float(np.mean([r["tv_bound"] for r in results])),
        action_flip_rate=float(np.mean([r["action_flipped"] for r in results])),
        max_bound_violation=float(max(r["value_gain"] - r["tv_bound"] for r in results)),
        states=results,
    )
    save(args.out, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--policy-a", required=True, help="e.g. mortal:models/baselines/mortal_community/mortal_582500.pth")
    p.add_argument("--policy-b", required=True, help="e.g. policy:models/policy/rl_v1_20261019.pt")
    p.add_argument("--min-turn", type=int, default=8)
    p.add_argument("--max-hands", type=int, default=8)
    p.add_argument("--deal-in-loss", type=float, default=8000.0)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=2026)
    run(p.parse_args())
