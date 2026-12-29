"""Composition study. Rows are policies, columns are ordered trios."""
from itertools import combinations, permutations
import numpy as np
POL=('pi0','rl_v1','it240','q_g1a','saint3','S42')
OPP=('Clone_Furo','Clone_Menzen','m582500','m298k')
T=tuple((j,j,j) for j in range(4))+tuple(combinations(range(4),3))
PERM=tuple(permutations(range(3)))
DEVICES=((25,0),(25,1),(70,0))
NG=32
WIDTH=25
BASE=2612178000
KEY=0x56384331
def device(group):
    return DEVICES[group%3]
def matchup(index,cell):
    i,j=divmod(cell,len(T))
    return [POL[i]]+[OPP[T[j][k]] for k in PERM[index%6]]
def seed0(i):return BASE+WIDTH*i
def valid(scores,ranks):
    assert ranks.shape==scores.shape==(WIDTH,4,4)
    assert (scores.sum(-1)==100000).all()
    assert np.array_equal(ranks,np.argsort(np.argsort(-scores,axis=-1,kind='stable'),axis=-1))
def order(index):
    # Ascending wall groups for checkpointing; randomize cell order independently of outcomes.
    return np.random.default_rng(261217+index).permutation(len(T)*len(POL))
