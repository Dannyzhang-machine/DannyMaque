"""Device-resident paired continuations for checking a GPU rules backend.

Runs distinct legal root actions from identical deals, with common random
numbers for subsequent decisions. This harness uses a legal random policy.
"""
import argparse
from dataclasses import replace
import time
import numpy as np

import jax
import jax.numpy as jnp
import mahjax
from mahjax.common.action import Action
from mahjax.common import logic
from mahjax.common.hand import Hand
from mahjax.common.constants import SENTINEL_TILE_ID
from roots import recorded_deals


def native_actions(state):
    """For each of the project's 46 decisions return a legal native ID or -1."""
    legal = state.legal_action_mask
    ids = jnp.arange(37)
    discards = jnp.where(legal[:37], ids, -1)
    discards = jnp.where(legal[Action.TSUMOGIRI] & (ids == state.round_state.last_draw),
                         Action.TSUMOGIRI, discards)

    def choose(*priorities):
        result = -1
        for action in reversed(priorities):
            result = jnp.where(legal[action], action, result)
        return result

    # A forced kan in KyokuSim selects the first concealed candidate before
    # considering an added kan. Native self-kan IDs specify the tile directly.
    kan_mask = legal[37:71]
    concealed = kan_mask & (state.players.hand[state.current_player] == 4)
    kan = jnp.where(legal[Action.OPEN_KAN], Action.OPEN_KAN,
                    jnp.where(jnp.any(kan_mask),
                              37 + jnp.argmax(jnp.where(jnp.any(concealed), concealed, kan_mask)), -1))
    specials = jnp.stack([choose(Action.RIICHI), choose(Action.CHI_L_RED, Action.CHI_L),
                          choose(Action.CHI_M_RED, Action.CHI_M), choose(Action.CHI_R_RED, Action.CHI_R),
                          choose(Action.PON_RED, Action.PON), kan, choose(Action.RON, Action.TSUMO),
                          choose(Action.KYUUSHU), choose(Action.PASS)])
    return jnp.concatenate((discards, specials))


def step_project_rules(env, state, action, key):
    after = env.step(state, action, key)
    third = ((action == Action.RON) & state.legal_action_mask[Action.RON]
             & (state.pending_winners.sum() == 2) & ~state.terminated)
    def settle_three():
        # KyokuSim pays all three winners. Disable the abortive-draw flag
        # only inside this particular ron, keeping the other draw rules.
        paid = logic._ron(state, replace(env.game_config, enable_special_abortive_draw=False))
        return paid.replace(terminated=jnp.bool_(True), step_count=state.step_count + 1)
    return jax.lax.cond(third, settle_three, lambda: after)


def from_deal(env, deck, dealer, round_id, scores, counters):
    dealer, round_id = dealer.astype(jnp.int8), round_id.astype(jnp.int8)
    winds = logic._calc_wind(dealer, 4)
    base = logic._make_state(env.State, current_player=dealer, dealer=dealer,
                             init_wind=((jnp.arange(4) - dealer + round_id) % 4).astype(jnp.int8),
                             seat_wind=winds, round=round_id, score=scores,
                             honba=counters[0], kyotaku=counters[1].astype(jnp.int8))
    hands = logic._deal_hands(deck, 4)
    waits = logic.v_can_win(jax.vmap(Hand.to_34)(hands), logic.TILE_RANGE)
    hidden = jnp.full(5, SENTINEL_TILE_ID, dtype=jnp.int8)
    assets = (deck, hidden.at[0].set(deck[9]), hidden.at[0].set(deck[8]), hands, waits)
    return logic._init_for_next_round_from_prepared(base, assets, env.game_config)


def seat_step(env, state, action, step_key, wall, cursors, live_count):
    # After a discard or the last pass the next live draw belongs to
    # the discarder's successor. Rinshan draws are a separate dead wall.
    r = state.round_state
    discarder = jnp.where(action == Action.PASS, r.last_player, state.current_player)
    seat = (discarder + 1) % 4
    order = (seat + jnp.arange(4)) % 4
    offsets = order + 4 * cursors[order]
    owner = order[jnp.argmax(offsets < live_count)]
    index = owner + 4 * cursors[owner]
    next_tile = wall[jnp.minimum(index, wall.shape[0] - 1)]
    # Setting only the live slot keeps rinshan and indicator slots intact.
    is_live = r.next_deck_ix >= state.constants.DEAD_WALL_TILES
    next_deck = r.deck.at[r.next_deck_ix].set(next_tile)
    prepared = state.replace(round_state=r.replace(deck=jnp.where(is_live, next_deck, r.deck)))
    after = step_project_rules(env, prepared, action, step_key)
    drew = (after.round_state.next_deck_ix == r.next_deck_ix - 1) & ~state.terminated
    valid = ~drew | ((index < live_count) & is_live &
                     (after.current_player == seat) & (after.round_state.last_draw == next_tile))
    return after, cursors.at[owner].add(drew.astype(jnp.int32)), valid


def make_runner(n):
    env = mahjax.make("red_4p", round_mode="single")

    step = jax.vmap(lambda s, a, k, w, c: seat_step(env, s, a, k, w, c, w.shape[0]))

    @jax.jit
    def run(policy_key, deals):
        roots = jax.vmap(lambda *row: from_deal(env, *row))(*deals)
        # Choose only roots with at least two legal alternatives for the report.
        mapping = jax.vmap(native_actions)(roots)
        mask = mapping >= 0
        first = jnp.argmax(mask, axis=1)
        last = mask.shape[1] - 1 - jnp.argmax(mask[:, ::-1], axis=1)
        eligible = first != last
        pair = lambda a: jnp.repeat(a, 2, axis=0)
        state = jax.tree.map(pair, roots)
        step_key, policy_key = jax.random.split(policy_key)
        forced = jnp.take_along_axis(mapping, jnp.stack((first, last), axis=1), axis=1)
        wall = pair(deals[0][:, 82:13:-1])
        state, cursors, valid = step(state, forced.reshape(-1), pair(jax.random.split(step_key, n)),
                                     wall, jnp.zeros((n * 2, 4), dtype=jnp.int32))
        def active(carry):
            state, _, steps, _, _, _ = carry
            return jnp.any(~state.terminated) & (steps < 512)

        def advance(carry):
            state, key, steps, decisions, cursors, valid = carry
            key, pick, transition = jax.random.split(key, 3)
            noise = pair(jax.random.uniform(pick, (n, mask.shape[1])))
            legal_map = jax.vmap(native_actions)(state)
            chosen = jnp.argmax(jnp.where(legal_map >= 0, noise, -1), axis=1)
            actions = jnp.take_along_axis(legal_map, chosen[:, None], axis=1)[:, 0]
            actions = jnp.where(state.legal_action_mask[:, Action.DUMMY], Action.DUMMY, actions)
            permitted = (actions >= 0) & jnp.take_along_axis(
                state.legal_action_mask, actions[:, None], axis=1)[:, 0]
            next_state, cursors, stream_ok = step(
                state, actions, pair(jax.random.split(transition, n)), wall, cursors)
            def freeze(old, new):
                done = state.terminated.reshape((-1,) + (1,) * (old.ndim - 1))
                return jnp.where(done, old, new)
            return (jax.tree.map(freeze, state, next_state), key, steps + 1,
                    decisions + (~state.terminated).sum(), cursors,
                    valid & (state.terminated | (permitted & stream_ok)))

        state, _, _, decisions, _, valid = jax.lax.while_loop(
            active, advance, (state, policy_key, jnp.int32(1), jnp.int32(n * 2), cursors, valid))
        conserved = (state.round_state.score.sum(axis=1) + 10 * state.round_state.kyotaku
                     == pair(deals[3].sum(axis=1) + 10 * deals[4][:, 1]))
        return (eligible, state.terminated & state.round_state.terminated_round & valid,
                decisions, state.round_state.score, conserved, mask)

    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", type=int, default=128)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--root-masks", help="Write GPU masks for independent Rust replay verification")
    args = parser.parse_args()
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU backend required")
    print(jax.devices(), flush=True)
    runner = make_runner(args.roots)
    deals = jax.device_put(recorded_deals(args.archive, args.roots, 1234))
    for seed in (41, 42, 43):
        start = time.perf_counter()
        eligible, done, decisions, scores, conserved, masks = jax.device_get(runner(jax.random.key(seed), deals))
        elapsed = time.perf_counter() - start
        if not done.all() or not eligible.all() or not conserved.all():
            raise RuntimeError(f"complete and valid={done.sum()}, distinct roots={eligible.sum()}, "
                               f"conserved={conserved.sum()}")
        if args.root_masks and seed == 41:
            np.save(args.root_masks, masks)
        print(f"{seed=} {eligible.sum()=} {done.sum()=} {int(decisions)=} "
              f"{elapsed=:.4f} decisions/s={int(decisions)/elapsed:.0f}", flush=True)
