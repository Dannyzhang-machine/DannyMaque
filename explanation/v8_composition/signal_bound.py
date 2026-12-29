"""Check a tight bound for a single round of the signal model in Supplement S2.

Part 1 uses rational probabilities, a local rule for each seat, enumeration of
tie-breaking rankings and no input telling a player which law was drawn. Part 2
checks arbitrary finite channels, payoffs and correlated rosters numerically.
No Mahjong results or checkpoints are used.
"""
from common8 import REPORT, tofile
from fractions import Fraction as F
from collections import Counter
from itertools import permutations, product, combinations
from functools import lru_cache
import numpy as np

K=3
TYPES=tuple(range(4))
CANDIDATES=(4,5)
ROSTERS=tuple(product(TYPES,repeat=K))
H=[t for t in ROSTERS if len(set(t))==1]
D=[t for t in ROSTERS if len(set(t))==3]
R=[t for t in ROSTERS if len(set(t))==2]
Z=H*3+D
assert (len(H),len(D),len(R),len(Z))==(4,24,36,36)
SUBS=[tuple(combinations(range(K),r)) for r in range(K+1)]
def marginal(p,s):
    c=Counter(tuple(t[j] for j in s) for t in p)
    return {k:F(v,len(p)) for k,v in c.items()}
def tv(a,b):
    return sum(abs(a.get(t,0)-b.get(t,0)) for t in a.keys()|b.keys())/2
def profile(p,q):
    return [sum(tv(marginal(p,s),marginal(q,s)) for s in subset)/len(subset) for subset in SUBS]
def upper(v,d):
    return 3*(4*d*(1-d)**2*v[1]+5*d*d*(1-d)*v[2]+2*d**3*v[3])

# A type emits either its identity or the common blank. Every seat uses
# only its own type and the three *other* signals in cyclic order.
def level(who,obs,problem):
    # The returned value is 2*Pr(top tier)-1, in {-1,0,1}.
    def interpret(revealed):
        n=len(set(revealed))
        if problem=='HD':
            if len(revealed)<2:return 0
            if n==1:return 1
            if n==len(revealed):return -1
            return 0
        assert problem=='ZR'
        if len(revealed)<3:return 0
        return -1 if n==2 else 1
    def side(candidate):
        return 1 if candidate==5 else -1
    xs=[s for s in obs if s in TYPES]
    cs=[s for s in obs if s in CANDIDATES]
    if who in CANDIDATES:
        if cs:return 0
        return side(who)*interpret(xs)
    if len(cs)!=1:return 0
    return -side(cs[0])*interpret([who]+xs)

@lru_cache(None)
def ranks_for_levels(levels):
    # Verify expected rank by enumerating all high-tier assignments and uniform
    # priority permutations. This uses no algebraic identity for expected rank.
    counts=np.zeros(4,dtype=int)
    total=0
    for tier in product(*[([0,1] if x==0 else [int(x>0)]) for x in levels]):
        for p in permutations(range(4)):
            order=sorted(p,key=lambda i:-tier[i])
            for k,i in enumerate(order):counts[i]+=3-2*k
            total+=1
    result=tuple(F(int(v),2*total) for v in counts)
    assert sum(result)==0
    # Match the centered-score settlement, scores in [0,3/2].
    for i in range(4):assert result[i]==F(4*levels[i]-sum(levels),4)
    return result

@lru_cache(None)
def by_masks(roster,problem):
    # Enumerate all 16 reveal patterns. A regime name is never passed to level.
    u=[0]*5
    for flags in product([0,1],repeat=4):
        emitted=[t if f else -1 for t,f in zip(roster,flags)]
        z=tuple(level(t,emitted[i+1:]+emitted[:i],problem) for i,t in enumerate(roster))
        u[sum(flags)]+=ranks_for_levels(z)[0]
    return tuple(u)

def evaluate(p,problem):
    def coeff(i):
        v=list(zip(*(by_masks((i,)+t,problem) for t in p)))
        return [sum(col)/len(p) for col in v]
    fitted=[coeff(i) for i in range(6)]
    def payoff(d):
        return [sum(v*d**j*(1-d)**(4-j) for j,v in enumerate(row)) for row in fitted]
    return payoff
def value(u,v):
    gamma=max(a-b for a,b in zip(u,v))-min(a-b for a,b in zip(u,v))
    j=(max(u)+max(v)-max(a+b for a,b in zip(u,v)))/2
    assert 0<=4*j<=gamma
    return gamma,j

def rational():
    out={}
    for problem,p,q in [('HD',H,D),('ZR',Z,R)]:
        a,b=evaluate(p,problem),evaluate(q,problem)
        v=profile(p,q)
        assert v==([0,0,1,1] if problem=='HD' else [0,0,0,1])
        vals=[]
        # Polynomial equality for the selected two programs can also be
        # established by comparing five distinct inputs of degree <= 4.
        for d in [F(0),F(1,100),F(1,20),F(1,10),F(1,5),F(1,4),F(1,2),F(5,6),F(1)]:
            x,y=a(d),b(d)
            assert x[5]==y[4]==-x[4]==-y[5]
            assert x[:4]==y[:4]==[0]*4
            gamma,j=value(x,y)
            assert 4*j==gamma==upper(v,d)
            # A common eligible state with probability d, otherwise silence.
            # Given that state all the degenerate signals remain independent.
            pooled=lambda fn:[(1-d)*x+d*y for x,y in zip(fn(F(0)),fn(F(1)))]
            h,r=value(pooled(a),pooled(b))
            assert 4*r==h==6*d
            vals.append({k:str(z) for k,z in dict(d=d,Gamma=gamma,J=j,rare_Gamma=h,rare_J=r).items()})
        out[problem]=dict(profile=list(map(str,v)),grid=vals)
    return out

def random_checks(total=1500):
    rng=np.random.default_rng(170472)
    ids=np.array(ROSTERS)
    tests=0
    # The laws need not agree on any of their low-order marginals.
    # Test the two sharp pairs, random dependent mixtures and non-disjoint
    # matched pairs with correlated rosters, using random cyclic own scores.
    def tab(p):
        x=np.zeros((4,4,4))
        for t in p:x[t]+=1/len(p)
        return x
    basis=[(tab(H),tab(D)),(tab(Z),tab(R))]
    def row(r):
        return rng.dirichlet(np.repeat(.3,r))
    worst=0.
    for rep in range(total):
        P,Q=basis[rep%2]
        if rep%4==0:P,Q=row(64).reshape(4,4,4),row(64).reshape(4,4,4)
        elif rep%4==1:
            mix=row(64).reshape(4,4,4)
            P,Q=(P+mix)/2,(Q+mix)/2
        # Six types sharing a finite alphabet of three signals.
        V=np.stack([row(3) for _ in range(6)])
        if rep%5==0:
            V=np.array([[0.,.5,.5],[.5,0.,.5],[.5,.5,0.]]*2)
        if rep%5==1:
            v=row(3)
            lam=rng.uniform(.001,1.)
            V=(1-lam)*v+lam*V
        diameter=np.abs(V[:,None,:]-V[None,:,:]).sum(2).max()/2
        dz=P-Q
        weight=0.
        for s in sum(SUBS,()):
            axes=tuple(i for i in range(3) if i not in s)
            v=np.abs(dz.sum(axis=axes)).sum()/2
            weight+=v*(1+len(s)/3)*diameter**len(s)*(1-diameter)**(3-len(s))
        y=rng.uniform(0,1,(6,3,3,3))
        # Directly integrate own scores first, then rotate all four seats.
        b=np.einsum('ijkl,aj,bk,cl->iabc',y,V,V,V,optimize=True)
        u=b-(b.transpose(3,0,1,2)+b.transpose(2,3,0,1)+b.transpose(1,2,3,0))/3
        m=np.ptp(np.einsum('ijkl,jkl->i',u[:,:4,:4,:4],dz))
        assert m<=2*weight+1e-12
        if weight>1e-10:
            worst=max(worst,m/(2*weight))
        tests+=1
    return dict(trials=tests,max_fraction_random_only=worst)
if __name__=='__main__':
    data=dict(sharp=rational(),random=random_checks(),unique_tier_patterns=ranks_for_levels.cache_info().currsize)
    tofile('signal_bound.json',data)
    print(data)
