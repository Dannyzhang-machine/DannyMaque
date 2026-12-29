"""A pair of frozen programs in *all* nonconstant four-seat assignments."""
from itertools import combinations,product
import numpy as np
PROGRAMS=('it240','saint3','rl_v1','pi0','S42','Clone_Furo','Clone_Menzen','L1','sp_open')
PAIRS=list(combinations(range(len(PROGRAMS)),2))
# Zero identifies the first member of a pair. All 14 assignments are distinct.
SEATS=sorted([t for t in product([0,1],repeat=4) if 0<sum(t)<4],key=lambda t:-sum(t))
assert len(PAIRS)==36 and len(SEATS)==14 and [t.count(0) for t in SEATS]==[1]*4+[2]*6+[3]*4
WIDTH=8
START=2612190000
KEY=0x56385239
def check(x):
    assert x.shape==(WIDTH,14,4) and (x.sum(-1)==100000).all() and np.all(x%100==0)
    np.testing.assert_array_equal(x,(x//100).astype('i2').astype(int)*100)
def order(block):
    return np.random.default_rng(17651+block).permutation(len(PAIRS))
def seed(b):return START+WIDTH*b
