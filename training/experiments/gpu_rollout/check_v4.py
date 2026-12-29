"""Export reference observations on Windows and compare reconstructed device rows in WSL."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


KINDS = ("dahai","chi","pon","daiminkan","ankan","kakan","dora","reach","reach_accepted","tsumo")


def reference(fixture, out):
    from prepare_midgame import tile, PlayerState, kyoku_lines, torch
    data = torch.load(fixture,map_location="cpu",weights_only=False)
    refs, histories = [], []
    for game, seat, ix in zip(*(data["batch"][k].tolist() for k in ("game_ref","seat","event_idx"))):
        state = PlayerState(seat)
        history = []
        for line in kyoku_lines(data["logs"][game][0].splitlines(),ix):
            state.update(line)
            e = json.loads(line)
            kind = e["type"]
            if kind=="start_kyoku":
                kind="dora"
            pai = e.get("dora_marker",e.get("pai"))
            consumed = list(map(tile,e.get("consumed",[])))
            history.append([KINDS.index(kind)+1,e.get("actor",-1),e.get("target",-1),
                            -1 if pai is None else tile(pai),*consumed,*([-1]*(4-len(consumed))),
                            int(e.get("tsumogiri",False))])
        histories.append(history)
        refs.append(state.encode_obs(4, False)[0])
    events = np.full((len(histories),max(map(len,histories)),9),-1,dtype=np.int32)
    for i,history in enumerate(histories):
        events[i,:len(history)] = history
    np.savez_compressed(out,events=events,obs=refs)


def compare(fixture, ref):
    import jax
    import mahjax
    from midgame import restore
    from public_v4 import public_rows
    assert jax.default_backend()=="gpu"
    f=np.load(fixture)
    r=np.load(ref)
    env=mahjax.make("red_4p",round_mode="single")
    @jax.jit
    def encode(ds,sc,l,seats,ix,events):
        s,ok,_=restore(env,jax.random.key(3),ds,sc,l,seats,ix)
        return jax.vmap(public_rows)(s,events),ok
    device,ok=jax.device_get(encode(tuple(f[f"d{i}"] for i in range(5)),f["script"],f["length"],
                                    f["seats"],f["live_ix"],r["events"]))
    assert ok.all()
    expected=r["obs"][:,:device.shape[1]]
    errors=~np.isclose(expected,device,rtol=1e-6,atol=1e-7)
    print("shape",device.shape,"differing cells",errors.sum(),flush=True)
    for a,b,c in np.argwhere(errors)[:12]:
        print(a,b,c,expected[a,b,c],device[a,b,c])
    print("rows",np.flatnonzero(errors.any(axis=(0,2))).tolist())
    if errors.any():raise SystemExit(1)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["reference","compare"])
    p.add_argument("input")
    p.add_argument("ref")
    a=p.parse_args()
    (reference if a.mode=="reference" else compare)(a.input,a.ref)
