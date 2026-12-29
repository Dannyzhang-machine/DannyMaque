"""Cyclic order and additive error are distinct properties.
Exact Hodge energy split by strict orders, cycles and ties on a complete tournament.
The Nash support certificate handles games with non-unique equilibrium mixtures.
"""
from axis_common import *
from scipy.optimize import linprog
from math import comb
import itertools as it
import warnings

def decompose(matrix,cycles=True,eps=0.):
    m=np.asarray(matrix,dtype=float)
    assert m.ndim==2 and m.shape[0]==m.shape[1] and np.allclose(m,-m.T,atol=1.e-10,rtol=1.e-10)
    n=len(m)
    if n<3:return None
    s=m.mean(1)
    g=s[:,None]-s[None,:]
    residual=m-g
    fan=lambda z:float((z*z).sum()/(n*(n-1)))
    u,v,w=map(fan,[m,g,residual])
    np.testing.assert_allclose(u,v+w,atol=1.e-11)
    out=dict(n=n,rms=np.sqrt(w),payoff_rms=np.sqrt(u),strength_rms=np.sqrt(v),
             fraction=w/u if u>1.e-17 else None,span=np.ptp(s))
    if not cycles:return out
    # Each ordered positive path i>j>k closes with k>i (strict cycle) or
    # shortcuts with i>k (transitive). O(n^3) time and O(n^2) storage.
    a=(m>eps).astype(float)
    r=np.maximum(m,0.)*a
    h=r*r
    pp=a@a
    ncyc=round((pp*a.T).sum()/3)
    ntra=round((pp*a).sum())
    ntot=comb(n,3)
    ntie=ntot-ncyc-ntra
    assert min(ntie,ncyc,ntra)>=0
    # For a cycle all margins have the same sign. For transitive triples,
    # the direct edge is traversed against its direction.
    rr=r@r
    cyclic=(pp*h.T).sum()+2*(rr*a.T).sum()
    trans=(pp*h).sum()+((h@a)*a).sum()+((a@h)*a).sum()+2*(rr*a).sum()
    trans-=2*(((r@a)*r).sum()+((a@r)*r).sum())
    total=n*(residual**2).sum()/2
    tie=total-cyclic-trans
    assert min(cyclic,trans,tie)>-3.e-10*max(1.,total,ntot*u)
    if abs(tie)<1e-12*max(1,total):tie=0.
    out.update(orders=dict(all=ntot,cycle=ncyc,transitive=ntra,tied=ntie),
               cycle_rate=ncyc/ntot,transitive_rate=ntra/ntot,
               triple_sq_sum=dict(all=total,cycle=cyclic,transitive=trans,tied=tie),
               fraction_cycle=cyclic/total if total>1.e-10 else None,
               fraction_transitive=trans/total if total>1.e-10 else None,
               fraction_tied=tie/total if total>1.e-10 else None)
    return out

def brute(M):
    out=np.zeros((3,2))
    for i,j,k in it.combinations(range(len(M)),3):
        x,y,z=M[i,j],M[j,k],M[k,i]
        t=2 if x==0 or y==0 or z==0 else (0 if (x>0)==(y>0)==(z>0) else 1)
        out[t]+=[1,(x+y+z)**2]
    return out

def profile(m,indices=None,bands=5):
    if indices is None:indices=np.argsort(m.mean(1),kind='stable')
    rows=[]
    for ix in np.array_split(indices,bands):
        x=m[np.ix_(ix,ix)]
        sub=decompose(x)
        if sub is not None:
            sub.update(strength=[m[ix].mean(1).min(),m[ix].mean(1).max()])
            s=m.mean(1);res=m[ix]-s[ix,None]+s[None,:]
            sub['global_rms']=np.sqrt(np.sum(res**2)/len(ix)/(len(m)-1))
        rows.append(sub)
    return rows

def lp_support(g):
    # Opponent plays x in a symmetric zero-sum game, so g x <= 0.
    # Strict complementarity provides x_i - (g x)_i > 0 at every i.
    # A strictly losing row cannot be used by any equilibrium; the remaining
    # support equals that of the unique maximum-entropy equilibrium.
    n=len(g)
    if n==1:return np.ones(1),1.
    assert np.allclose(g,-g.T,atol=1.e-11)
    m=g/max(np.max(np.abs(g)),1e-15)
    A=np.block([[m,np.zeros((n,1))],[m-np.eye(n),np.ones((n,1))]])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        sol=linprog(np.r_[np.zeros(n),-1.],A_ub=A,b_ub=np.zeros(n*2),
               A_eq=np.r_[np.ones(n),0][None,:],b_eq=[1.],bounds=(0,None),method='highs',
               options={'threads':1,'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    if not sol.success:raise ArithmeticError(sol.message)
    prob=sol.x[:n]
    if sol.x[n]<1e-9:raise ArithmeticError('small strict complementarity margin')
    return prob,sol.x[n]

def top(g):
    n=len(g)
    # Begin with a restricted subgame. Terminate only on a verified full certificate.
    least=g.min(1)
    weak=np.flatnonzero(least>=0)
    if len(weak):
        v=np.zeros(n)
        v[weak]=1/len(weak)
        slack=g@v
        if np.all(slack[least<0]<-1.e-11):
            return weak,v,float(min(1/len(weak),np.min(-slack[least<0],initial=1.)))
    ids=np.array([np.argmax(g.mean(1))])
    for _ in range(n+1):
        p,t=lp_support(g[np.ix_(ids,ids)])
        x=np.zeros(n);x[ids]=p
        pay=g@x
        unfilled=np.ones(n,dtype=bool)
        unfilled[ids]=False
        include=np.flatnonzero(unfilled&(pay>=-1.e-10))
        if len(include):
            pick=include[np.argsort(-pay[include],kind='stable')[:max(8,len(ids)//2)]]
            ids=np.r_[ids,pick]
            continue
        # Purge any mass below numerical noise and re-test both equalities and inequalities.
        support=np.flatnonzero(x>t*.5)
        x[x<=t*.5]=0.
        x/=x.sum()
        pay=g@x
        margin=min(np.min(x[support]),np.min(-pay[x==0],initial=1.))
        error=np.max(abs(pay[support]))
        if margin<1e-11 or error>min(1.e-7,.02*margin):
            raise ArithmeticError('inconclusive support certificate')
        return support,x,float(margin)
    raise ArithmeticError('non-convergence')
def clusters(m,keep=False):
    idx=np.arange(len(m))
    result=[]
    while len(idx):
        try:
            loc,w,margin=top(m[np.ix_(idx,idx)])
        except ArithmeticError as ex:
            return dict(complete=False,reason=str(ex),certified=len(result),remaining=len(idx),rows=result)
        chosen=idx[loc]
        assert len(chosen)>0
        sub=dict(size=len(chosen),strength=m[chosen].mean(),margin=margin,
                 worst_equilibrium_violation=float(np.abs(m[np.ix_(chosen,idx)]@w).max()))
        if keep:sub.update(ids=chosen.tolist(),prob=w[loc].tolist())
        result.append(sub)
        idx=idx[~np.isin(idx,chosen)]
    sizes=np.array([v['size'] for v in result])
    assert sizes.sum()==len(m)
    return dict(complete=True,sizes=sizes,strengths=[v['strength'] for v in result],
                n_layers=len(result),max_support=int(sizes.max()),first=int(sizes[0]),last=int(sizes[-1]),
                min_certificate=min(v['margin'] for v in result),max_tie_error=max(v['worst_equilibrium_violation'] for v in result),
                rows=result if keep else None)
def check():
    for n in range(3,20):
        rng=np.random.default_rng(n)
        for k in [1,4,1000]:
            x=rng.integers(-k,k+1,size=(n,n))
            m=(x-x.T)/(k*2)
            v=decompose(m);z=brute(m)
            for j,tag in enumerate(('cycle','transitive','tied')):
                np.testing.assert_allclose([v['orders'][tag],v['triple_sq_sum'][tag]],z[j],atol=1.e-10)
            c=clusters(m)
            assert c['complete'],c
    from same_top import inputs
    for k in [0,3]:
        q=clusters(inputs(k)[0]/1000)
        assert q['sizes'].tolist()==[1,3,5,3,1]
    print('51 direct triple and LP test matrices; two 13-strategy top profiles validated.')
if __name__=='__main__':check()
