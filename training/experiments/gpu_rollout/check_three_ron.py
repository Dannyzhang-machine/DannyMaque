"""Run on Windows (rust) and WSL (gpu) against the same constructed triple ron."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def fixture():
    # One East in each hand; each non-dealer has a half-flush waiting on East.
    hands = [["E", "S", "S", "W", "W", "N", "N", "P", "P", "F", "F", "C", "C"]]
    for suit in "mps":
        hands.append([rank + suit for rank in "123123456789"] + ["E"])
    return dict(type="start_kyoku", bakaze="E", kyoku=1, honba=1, kyotaku=2,
                oya=0, scores=[25000, 24000, 24000, 25000], tehais=hands, dora_marker="9m")


def rust(start):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "selfplay/mjselfplay"))
    from libriichi.arena import KyokuSim

    class Agent:
        name, engine_type, version = "win", "mortal", 4
        is_oracle = enable_quick_eval = enable_rule_based_agari_guard = False
        def react_batch(self, obs, masks, invisible_obs):
            mask = np.asarray(masks)
            actions = [43 if row[43] else int(np.flatnonzero(row)[0]) for row in mask]
            return actions, np.zeros(mask.shape).tolist(), mask.tolist(), [True] * len(mask)

    prefix = [json.dumps(start), json.dumps(dict(type="tsumo", actor=0, pai="9p"))]
    result, = KyokuSim().run([Agent()], [(prefix, 0, 27, 17, [0] * 4)])
    error, scores, pot, won, _, aborted, _ = result
    assert not error and pot == 0 and won and not aborted, result
    return list(scores)


def gpu(start):
    import jax
    import jax.numpy as jnp
    import mahjax
    from mahjax.common.action import Action
    from paired import from_deal, step_project_rules
    from roots import tile

    assert jax.default_backend() == "gpu"
    env = mahjax.make("red_4p", round_mode="single")
    deck = np.full(136, -1, np.int8)
    deck[84:] = [tile(t) for hand in start["tehais"] for t in hand]
    deck[83], deck[9] = tile("9p"), tile("9m")
    total = np.array([4]*34 + [1]*3)
    total[[4, 13, 22]] -= 1
    deck[deck < 0] = np.repeat(np.arange(37), total - np.bincount(deck[deck >= 0], minlength=37))
    state = jax.jit(lambda d: from_deal(env, d, jnp.int8(0), jnp.int8(0),
                                         jnp.array(start["scores"]) // 100, jnp.array([1, 2])))(deck)
    step = jax.jit(lambda s, a: step_project_rules(env, s, a, jax.random.key(17)))
    for action in (27, Action.RON, Action.RON, Action.RON):
        assert bool(state.legal_action_mask[action])
        state = step(state, jnp.int32(action))
    assert bool(state.terminated) and int(state.round_state.kyotaku) == 0
    assert np.asarray(state.players.has_won).tolist() == [False, True, True, True]
    return (np.asarray(state.round_state.score) * 100).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["rust", "gpu"])
    args = parser.parse_args()
    print((rust if args.backend == "rust" else gpu)(fixture()))
