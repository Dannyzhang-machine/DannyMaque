"""GPU rules side of the differential real-policy runner; JSON lines on stdin/stdout."""
import json
import sys
import jax
import jax.numpy as jnp
import mahjax
from mahjax.ui.mjai import encode_step
from mahjax.ui.rules import rules_for
import numpy as np
from paired import native_actions, seat_step
from midgame import restore


def main():
    fixture = np.load(sys.argv[1])
    ids = json.loads(input())
    env = mahjax.make("red_4p",round_mode="single")
    rules = rules_for("red_4p")
    ix = fixture["live_ix"][ids]
    pool = fixture["d0"][ids]
    wall = jnp.asarray(np.take_along_axis(pool,np.maximum(ix[:,None]-np.arange(70),0),axis=1))
    count = jnp.asarray(ix-13)
    states, valid, _ = jax.jit(lambda ds,sc,l,s,i: restore(
        env,jax.random.key(0),ds,sc,l,s,i))(tuple(fixture[f"d{i}"][ids] for i in range(5)),
            fixture["script"][ids],fixture["length"][ids],fixture["seats"][ids],ix)
    if not bool(jnp.all(valid)):
        raise RuntimeError("prefix replay mismatch")
    cursors = jnp.zeros((len(ids),4),dtype=jnp.int32)
    mappings = jax.jit(jax.vmap(native_actions))
    advance = jax.jit(jax.vmap(lambda st,a,w,c,n: seat_step(env,st,a,jax.random.key(1),w,c,n)))
    events = [[] for _ in ids]
    aborted = np.zeros(len(ids),dtype=bool)
    for _ in range(512):
        public = jax.device_get(states)
        maps = np.asarray(mappings(states))
        finished = np.asarray(public.terminated)
        won = np.asarray(public.players.has_won)
        dealer = public.round_state.dealer
        tenpai = np.asarray(public.players.can_win).any(axis=-1)
        renchan = aborted | won[np.arange(len(ids)),dealer] | (~won.any(axis=1) & tenpai[np.arange(len(ids)),dealer])
        print(json.dumps(dict(events=events,done=finished.tolist(),seats=public.current_player.tolist(),
                              maps=maps.tolist(),scores=(public.round_state.score*100).tolist(),
                              pot=public.round_state.kyotaku.tolist(),won=won.any(axis=1).tolist(),
                              renchan=renchan.tolist(),aborted=aborted.tolist())),flush=True)
        if finished.all():
            return
        actions = np.array(json.loads(input()))
        aborted |= (actions == rules.KYUUSHU) & ~finished
        next_state, cursors, valid = advance(states,actions,wall,cursors,count)
        after = jax.device_get(next_state)
        if not (np.asarray(valid) | finished).all():
            raise RuntimeError("seat draw stream mismatch")
        events = []
        for i,a in enumerate(actions):
            if finished[i]:
                events.append([])
            else:
                get = lambda s: jax.tree.map(lambda x:x[i],s)
                events.append(encode_step(rules,get(public),int(a),get(after)))
        states = jax.tree.map(lambda old,new:jnp.where(
            jnp.reshape(finished,(-1,)+(1,)*(new.ndim-1)),old,new),states,next_state)
    raise RuntimeError("step bound exceeded")


if __name__=="__main__":
    main()
