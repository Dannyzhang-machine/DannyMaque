"""CPU replay of matched human discards. Workers return compressed public observations."""
import json
import zlib
import numpy as np
import zstandard
from census import raw_game, decode
from settings import archive
from common import BASE, TILES, load_libriichi

TILE = {s:i for i,s in enumerate(TILES)}


def exact_ron(states, actor, rel, prefix, mask):
    target = (actor+rel+1)%4
    st = states[target]
    truth = np.zeros(34,dtype=bool)
    if st.at_furiten:
        return truth
    waits = np.asarray(list(st.waits),dtype=bool)
    if not waits.any():
        return truth
    for tile in np.intersect1d(np.flatnonzero(waits),np.unique(BASE[np.flatnonzero(mask[:37])])):
        a = next(int(v) for v in np.flatnonzero(mask[:37]) if BASE[v]==tile)
        judge = load_libriichi().state.PlayerState(target)
        for line in prefix:
            judge.update(line)
        event = dict(type="dahai",actor=actor,pai=TILES[a],tsumogiri=states[actor].last_self_tsumo()==TILES[a])
        truth[tile] = judge.update(json.dumps(event)).can_ron_agari
    return truth


def extract(game):
    mode,year,offset,size,ids = game
    with archive(year).open("rb") as stream:
        raw = raw_game(stream,offset,size,zstandard.ZstdDecompressor())
    log = decode(raw)
    lines = raw.decode("utf8").splitlines()
    lib = load_libriichi()
    active = range(4) if mode=="C2" else [i for i,p in enumerate(ids) if p]
    states = {i:lib.state.PlayerState(i) for i in active}
    obs_chunks, mask_rows, people, acts, rels, truths = [],[],[],[],[],[]
    obs_buf = []
    skipped = {"riichi_declaration":0,"announcement_mask":0}
    pending = set()
    prefix = []
    for idx,(e,line) in enumerate(zip(log,lines)):
        kind=e["type"]
        actor=e.get("actor")
        if kind=="start_kyoku":
            prefix=[];pending.clear()
        if kind=="reach":
            pending.add(actor)
        if kind=="dahai" and actor in states:
            mark = actor in pending
            pending.discard(actor)
            targets = [(ids[actor],-1)] if mode=="A1" else [
                (ids[(actor+rel+1)%4],rel) for rel in range(3) if ids[(actor+rel+1)%4]]
            if mark and mode=="A1":
                skipped["riichi_declaration"]+=1
            elif targets:
                o,m=states[actor].encode_obs(4,False)
                o=np.asarray(o,dtype=np.float32); m=np.asarray(m,dtype=bool)
                action=TILE[e["pai"]]
                if not m[action]:
                    if idx and log[idx-1]["type"] in ("dora","reach_accepted"):
                        skipped["announcement_mask"]+=1
                    else:
                        raise ValueError((mode,year,offset,idx,e,"illegal replay"))
                else:
                    for p,rel in targets:
                        if rel>=0:
                            base_choices=np.unique(BASE[np.flatnonzero(m[:37])])
                            gb=o[730+7*rel]>.5
                            if (~gb[base_choices]).sum()<2:
                                continue
                            truths.append(exact_ron(states,actor,rel,prefix,m))
                        obs_buf.append(o);mask_rows.append(m);people.append(p)
                        acts.append(action);rels.append(rel)
                        if len(obs_buf)==32:
                            obs_chunks.append(zlib.compress(np.stack(obs_buf).tobytes(),1))
                            obs_buf=[]
        for state in states.values():
            state.update(line)
        if mode=="C2":
            prefix.append(line)
    if obs_buf:
        obs_chunks.append(zlib.compress(np.stack(obs_buf).tobytes(),1))
    return obs_chunks,np.asarray(mask_rows),people,np.asarray(acts),np.asarray(rels),np.asarray(truths),skipped
