"""Complete native KyokuSim branches through hanchan termination with paired future deals."""
import json

import numpy as np
from common import TILES,load_libriichi,stable
from mjeval.rollout import next_boundary

WINDS=list("ESWN")


def new_deal(boundary,wall):
    kyoku,honba,pot,*hundreds=map(int,boundary)
    rng=np.random.default_rng(stable(wall,kyoku,honba))
    tiles=[t for i,t in enumerate(TILES[:34]) for _ in range(3 if i in (4,13,22) else 4)]+TILES[34:]
    rng.shuffle(tiles)
    dealer=kyoku%4
    start=dict(type="start_kyoku",bakaze=WINDS[kyoku//4],kyoku=dealer+1,honba=honba,
               kyotaku=pot,oya=dealer,scores=[x*100 for x in hundreds],dora_marker=tiles[52],
               tehais=[tiles[i*13:(i+1)*13] for i in range(4)])
    return [json.dumps(start),json.dumps(dict(type="tsumo",actor=dealer,pai=tiles[53]))]


def completed(prefix,seat,actions,engines,seeds):
    start=prefix[0]
    k=4*WINDS.index(start["bakaze"])+start["kyoku"]-1
    initial=np.array([k,start["honba"],start["kyotaku"],*[p//100 for p in start["scores"]]])
    lines=[json.dumps(e) for e in prefix]
    sim=load_libriichi().arena.KyokuSim()
    pending=[(a,w,initial,lines,seat,a) for a in sorted(actions) for w in seeds]
    finals={a:{} for a in actions}
    while pending:
        jobs=[(pre,s,act,stable(w,int(b[0]),int(b[1]),"wall"),[0,1,2,3]) for _,w,b,pre,s,act in pending]
        results=sim.run(engines,jobs)
        if len(results)!=len(pending):
            raise RuntimeError("missing simulation result")
        following=[]
        for (a,w,b,*_),res in zip(pending,results):
            if res[0]:raise RuntimeError(res[0])
            nxt,final=next_boundary(b,res)
            if final is None:
                following.append((a,w,nxt,new_deal(nxt,w),int(nxt[0])%4,-1))
            else:
                rank=np.argsort(np.argsort(-final,kind="stable"))
                finals[a][w]=dict(scores=final.tolist(),ranks=rank.tolist())
        pending=following
    return {a:[values[w] for w in seeds] for a,values in finals.items()}
