"""Keep composition order randomization independent of the policies, deals and outcomes.
The last two groups were reassigned at the start due to shared-node heat.
"""
from itertools import permutations, product
import numpy as np
POL=('pi0','rl_v1','it240','q_g1a','saint3','S42')
OPP=('Clone_Furo','Clone_Menzen','m582500','m298k')
DEVICES=((25,0),(25,1),(70,0))
T=(0,1,2)
NG=32
WIDTH=25
BASE=2612178000
KEY=0x56384331
def device(group):
    return {26:(25,0),29:(25,1)}.get(group,DEVICES[group%3])
def pairs():
    output=[]
    for dev in DEVICES:
        gs=[g for g in range(NG) if device(g)==dev]
        assert len(gs)%2==0
        output.extend(zip(gs[::2],gs[1::2]))
    return output

def schedule():
    out={}
    for i,(g,h) in enumerate(pairs()):
        selectors=list(product(range(4),range(3)))
        rng=np.random.default_rng(26121743+i)
        rng.shuffle(selectors)
        inds=[6*k+p for k in (g,h) for p in range(6)]
        for index,(singleton,shift) in zip(inds,selectors):
            rows=[]
            for j,x in enumerate(t for t in range(4) if t!=singleton):
                triplet=[x]*3
                triplet[(shift+j)%3]=singleton
                rows.append(tuple(triplet))
            out[index]=rows
        all_36=[r for b in inds for r in out[b]]
        assert len(set(all_36))==len(all_36)==36 and all(len(set(t))==2 for t in all_36)
    assert sorted(out)==list(range(192))
    return out
GRID=schedule()
def matchup(index,cell):
    i,j=divmod(cell,3)
    return [POL[i]]+[OPP[k] for k in GRID[index][j]]
def seed0(i):return BASE+WIDTH*i
def valid(scores,ranks):
    assert ranks.shape==scores.shape==(WIDTH,4,4)
    assert (scores.sum(-1)==100000).all()
    assert np.array_equal(ranks,np.argsort(np.argsort(-scores,axis=-1,kind='stable'),axis=-1))
def order(index):
    return np.random.default_rng(361217+index).permutation(3*len(POL))
