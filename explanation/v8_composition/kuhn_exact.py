"""Exact 4-player Kuhn comparison. Fixed opponent policies, unrestricted focal best responses.
No stochastic sampling. Integer reach and payoff coefficients. See exact_checks.py for
independent tests. A lineup label identifies a multiset; its seat assignment is hidden.
"""
import itertools as it
import numpy as np

NAMES=('selective','balanced','maniac','tight','station','timid','uniform')
C=tuple(it.permutations(range(5),4))
ORDER=tuple(it.product(range(7),repeat=3))
OID={t:k for k,t in enumerate(ORDER)}
MULTI=tuple(it.combinations_with_replacement(range(7),3))
UTYPES=('rank','quarter_chips','probability','left','across','right')
# 120 deals, 4 possible focal seats, each opponent's realization probability / 200.
# Ranks, pairwise half-wins and net chips are stored in quarter units.
DEN=120*4*200**3*4
RULES={
'standard':(0,0,None),
'restricted':(3,0,None),
'fee':(0,1,None),
'retuned_standard':(0,0,((4,100,4),(3,100,4))),
'retuned_restricted':(3,0,((4,100,4),(3,0,4))),
'retuned_fee':(0,1,((4,100,4),(3,100,4))),
}
# Entries are probabilities times 100. Compare archived reoptimization settings.
def policies(rule):
    low,fee,tuned=RULES[rule]
    params=list(tuned or [(4,5,3),(3,22,3)])+[(0,0,0),(4,0,4),(5,0,0),(5,0,5)]
    return np.asarray([[[int((100 if c>=cut else bluff) if c>=low else 0),
                         100*int(c>=call)] for c in range(5)] for cut,bluff,call in params]
                       +[[[50*int(c>=low),50] for c in range(5)]],dtype='i8')

def call_slot(rel,prior):
    '''Nonzero relative bettor seat. Responders are cyclic, so there are 3-rel earlier responses.'''
    assert len(prior)==3-rel
    return (2,10,14)[rel-1]+2*sum(int(a)<<k for k,a in enumerate(prior))
# per focal seat, the bet has followed a preceding check by the focal player if bettor > seat
PREV_CHECK=np.array([[(s+k)%4>s for k in [1]*4+[2]*2+[3]] for s in range(4)])[:,None,:]
def weights(policy):
    '''Realization weights for fixed focal play, in 1/10000; slot 0 check, slot 1 bet.
    The remaining 7 pairs are two possible responses to each observed bet history.'''
    b,call=policy.T
    w=np.empty((4,5,16),dtype='i8')
    w[:,:,0]=(100-b)*100
    w[:,:,1]=b*100
    reach=np.where(PREV_CHECK,(100-b)[None,:,None],100)
    w[:,:,2::2]=reach*(100-call)[None,:,None]
    w[:,:,3::2]=reach*call[None,:,None]
    return w
def allpaths():
    yield [(s,0,False) for s in range(4)],None,[]
    for b in range(4):
        for y in it.product((False,True),repeat=3):
            actions=[(s,0,False) for s in range(b)]+[(b,0,True)]
            actions.extend(((b+k+1)%4,1,val) for k,val in enumerate(y))
            yield actions,b,list(y)

def coefficients(rule,custom=None):
    '''Tabulate linear return coefficients for any behavioral response.
    All terminal trajectories carry opponent reach only. Histories with the
    same public actions, focal seat and private card share the same slot.'''
    low,fee,_=RULES[rule]
    policies7=policies(rule) if custom is None else custom
    n=len(policies7)
    deals=np.array(C)
    tensor=np.zeros((n**3,4,5,16,len(UTYPES)),dtype='i8')
    for actions,b,y in allpaths():
        paid=np.full(4,4,dtype='i8')
        live=np.ones(4,dtype=bool)
        if b is not None:
            for k,u in enumerate(y):live[(b+k+1)%4]=u
            paid+=4*live
        winner=np.where(live,deals,-1).argmax(1)
        chips=np.tile(-paid,(120,1))
        chips[np.arange(120),winner]+=paid.sum()
        if b is not None: chips[:,b]-=fee
        law=np.full((4,n,120),200,dtype='i8')
        for s,what,take in actions:
            probs=policies7[:,deals[:,s],what]
            law[s]*=probs if take else (100-probs)
            assert not np.any(law[s]%100)
            law[s]//=100
        for f in range(4):
            opp=[(f+r)%4 for r in (1,2,3)]
            w=law[opp[0]][:,None,None]*law[opp[1]][None,:,None]*law[opp[2]][None,None,:]
            w=w.reshape(n**3,120)
            assert w.max()<=200**3
            pair=2*np.sign(chips[:,f,None]-chips[:,opp])
            payoff=np.column_stack([pair.sum(1),chips[:,f],np.full(120,4,dtype='i8'),pair])
            if b is None:slot=0
            elif f==b: slot=1
            else:
                prior=(f-b)%4-1
                slot=call_slot((b-f)%4,y[:prior])+int(y[prior])
            for c in range(5):
                select=deals[:,f]==c
                tensor[:,f,c,slot]+=w[:,select]@payoff[select]
    # Ineligible bets must not be used by the maximization over first moves.
    assert (tensor[...,0]==tensor[...,3:].sum(-1)).all()
    return tensor

def strategy(a,low,secondary=None):
    '''Backward induction. If tied, break ties by the secondary return.
    No seat assignment, deal or opponent type is revealed to this maximization.'''
    def take(x,y,s,t):
        return (x>y)|((x==y)&(s>t))
    b=np.zeros_like(a) if secondary is None else secondary
    call=take(a[...,3::2],a[...,2::2],b[...,3::2],b[...,2::2])
    def difference(m):
        after=np.where(call,m[...,3::2],m[...,2::2])
        return m[...,1]-m[...,0]-(after*PREV_CHECK).sum(-1)
    bet=take(difference(a),0,difference(b),0)
    bet[...,:low]=False
    w=np.zeros_like(a)
    w[...,0]=~bet
    w[...,1]=bet
    live=~(bet[...,None]&PREV_CHECK)
    w[...,2::2]=live&~call
    w[...,3::2]=live&call
    return w

def br(a,low):
    return (strategy(a,low)*a).sum((-1,-2,-3))
def fixed(coef,rule):
    return np.array([(weights(p)*coef).sum((-1,-2,-3)) for p in policies(rule)])

def aggregate(arr):
    # six seat assignments counting multiplicities. Full seat effect averaged in DEN.
    idx=np.array([[OID[q] for q in it.permutations(t)] for t in MULTI])
    return arr[idx].sum(1)
def solve_hidden(a,b,low,den):
    '''Equal probability H or D. Welfare, revealed value, two-direction transfer, residual envelope.'''
    m=br(a,low)
    n=br(b,low)
    total=br(a+b,low)
    twice=m+n-total
    span=br(a-b,low)+br(b-a,low)
    assert 0<=2*twice<=span
    def losses(u,v):
        opt=br(v,low)
        return [(opt-(strategy(u,low,sgn*v)*v).sum())/den for sgn in (1,-1)]
    return dict(H=m/den,D=n/den,pooled=total/(2*den),J=twice/(2*den),gamma=span/den,
                H_to_D_best_worst=losses(a,b),D_to_H_best_worst=losses(b,a))

def summary(rule,co,utility='rank',nonly=False):
    '''Compute exact values before dividing by a common denominator.'''
    low=RULES[rule][0]
    base=co[...,UTYPES.index(utility)]
    arr=aggregate(base)
    den=DEN*6
    fix=fixed(arr,rule)
    allval=br(arr,low)
    assert (10000*allval>=fix.max(0)).all()
    assert np.all(fixed(co[...,2],rule)==10000*DEN)
    assert np.all(br(co[...,2],low)==DEN)
    assert np.all(br(-co[...,2],low)==-DEN)
    H=[MULTI.index((j,j,j)) for j in range(7)]
    singles=fix[:,H]/(10000*den)
    if utility=='rank': np.testing.assert_allclose(np.diag(singles),0,atol=1e-14)
    unique=sorted(set(next(i for i,v in enumerate(policies(rule)) if np.array_equal(p,v)) for p in policies(rule)))
    cases=[]
    for group in it.combinations(range(7),4):
        hh=[H[k] for k in group]
        sets=list(it.combinations(group,3))
        dd=[MULTI.index(t) for t in sets]
        u,v=arr[hh].sum(0),arr[dd].sum(0)
        hidden=solve_hidden(u,v,low,4*den)
        hu,hv=fix[:,hh].sum(1),fix[:,dd].sum(1)
        menu=dict(H=hu.max(),D=hv.max(),pooled=(hu+hv).max()/2,
                  J=(hu.max()+hv.max()-(hu+hv).max())/2,gamma=np.ptp(hu-hv))
        menu={k:x/(4*den*10000) for k,x in menu.items()}
        assert 0<=menu['J']<=menu['gamma']/4+1.e-13
        for which,inds in [('H',hh),('D',dd)]:
            hidden['V'+which]=(allval[inds].sum()-br(arr[inds].sum(0),low))/(4*den)
            menu['V'+which]=(fix[:,inds].max(0).sum()-fix[:,inds].sum(1).max())/(4*den*10000)
        ordered=np.array([OID[perm] for tup in sets for perm in it.permutations(tup)])
        known=br(base[ordered],low).sum()
        hidden['V_positions_given_D']=(known-allval[dd].sum())/(4*den)
        assert hidden['V_positions_given_D']>=0
        cases.append(dict(group=list(group),distinct=len(set(group)&set(unique))==4,full=hidden,menu=menu))
    closures=[]
    for k,t in enumerate(MULTI):
        h=[H[x] for x in t]
        delta=arr[k]*3-arr[h].sum(0)
        residual=fix[:,k]*3-fix[:,h].sum(1)
        full=(br(delta,low)+br(-delta,low))/(3*den)
        # Can every pair's gain be inferred exactly from a mixture of homogeneous matches?
        menu=np.ptp(residual)/(3*den*10000)
        assert menu<=full+1e-12
        closures.append(dict(t=list(t),types=len(set(t)),span_menu=menu,span_full=full))
    def stats(cases,which):
        data=[c[which] for c in cases]
        by={}
        for key in ['VH','VD','J','gamma']+(['V_positions_given_D'] if which=='full' else []):
            v=np.array([c[key] for c in data])
            by[key]=dict(mean=float(v.mean()),median=float(np.median(v)),max=float(v.max()),
                         positive=int((v>1.e-12).sum()),max_at=cases[v.argmax()]['group'])
        return by
    dist=[c for c in cases if c['distinct']]
    return dict(rule=rule,unit=utility,unique=unique,n_distinct=len(dist),matrix=singles.tolist(),
                fixed7=stats(cases,'menu'),full=stats(cases,'full'),
                distinct7=stats(dist,'menu'),distinct_full=stats(dist,'full'),
                cases=cases,closure=closures)
