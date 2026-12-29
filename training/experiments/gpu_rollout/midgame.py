"""Restore frozen KyokuSim decision points on device and check their public state."""
import argparse
import jax
import jax.numpy as jnp
import mahjax
from mahjax.common.action import Action
import numpy as np
from paired import from_deal, native_actions, step_project_rules


def restore(env, key, deals, script, lengths, seats, live_ix):
    states = jax.vmap(lambda *row: from_deal(env, *row))(*deals)
    n = len(seats)
    idx = jnp.arange(n)
    def body(carry):
        s, cursor, valid, tick = carry
        actor, move = script[idx, cursor].T
        pending = cursor < lengths
        active = valid & (pending | (s.current_player != seats) | (s.round_state.next_deck_ix > live_ix))
        match = pending & (s.current_player == actor) & s.legal_action_mask[idx, move]
        a = jnp.where(match, move, Action.PASS)
        ok = s.legal_action_mask[idx, a] & ~s.terminated
        after = jax.vmap(lambda st, ac: step_project_rules(env, st, ac, key))(s, a)
        def keep(old, new):
            return jnp.where((active & ok).reshape((-1,)+(1,)*(old.ndim-1)),new,old)
        return (jax.tree.map(keep,s,after), cursor+(active & ok & match),
                valid & (~active | ok), tick+1)
    def cond(carry):
        s,cursor,valid,tick = carry
        return (tick < 512) & jnp.any(valid & ((cursor < lengths) | (s.current_player != seats) | (s.round_state.next_deck_ix > live_ix)))
    states,cursor,valid,_ = jax.lax.while_loop(
        cond,body,(states,jnp.zeros(n,jnp.int32),jnp.ones(n,bool),jnp.int32(0)))
    return states, valid & (cursor==lengths) & (states.current_player==seats) & (states.round_state.next_deck_ix==live_ix), cursor


def main():
    p=argparse.ArgumentParser()
    p.add_argument("fixture")
    args=p.parse_args()
    assert jax.default_backend()=="gpu"
    f=np.load(args.fixture)
    env=mahjax.make("red_4p",round_mode="single")
    @jax.jit
    def check(deals,script,length,seats,live_ix):
        s,ok,cursor=restore(env,jax.random.key(41),deals,script,length,seats,live_ix)
        return ok,cursor,jax.vmap(native_actions)(s)>=0,s.players.hand[jnp.arange(len(seats)),seats]
    ok,cursor,masks,hands=jax.device_get(check(tuple(f[f"d{i}"] for i in range(5)),
                                              f["script"],f["length"],f["seats"],f["live_ix"]))
    mask_ok=(masks==f["masks"]).all(axis=1)
    hand_ok=(hands==f["hands"]).all(axis=1)
    print(f"restored {ok.sum()}/{len(ok)}, hand and mask verified {(ok & hand_ok & mask_ok).sum()}")
    for i in np.flatnonzero(~(ok & hand_ok & mask_ok))[:12]:
        print(i,"cursor",cursor[i],"/",f["length"][i],"seat",f["seats"][i],
              "hand",hand_ok[i],"mask diff",np.flatnonzero(masks[i]!=f["masks"][i]).tolist())
    if not (ok & hand_ok & mask_ok).all():
        raise SystemExit(1)


if __name__=="__main__":
    main()
