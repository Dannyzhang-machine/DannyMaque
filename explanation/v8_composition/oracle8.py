"""Evaluate the value of knowing the table before choosing a frozen program.
Internally schedules are deterministic selectors. Randomization cannot improve a
linear payoff over either menu. All target and reference comparisons are paired.
"""
import itertools as it
from functools import lru_cache
import numpy as np
from scipy.stats import t as student
from common8 import stats,groups_of,STRATA,FOLD,N,POL

def sample_gain(arr,schedule,base):
    return (arr[:,schedule,np.arange(arr.shape[2])]-arr[:,base,:]).mean(1)

def covariance_by_stratum(a,st):
    x=a.reshape(len(a),-1)
    ids=groups_of(st)
    return (np.array([np.cov(x[ix],rowvar=False)*len(ix)/len(x)**2 for ix in ids]),
            np.array([len(ix)-1 for ix in ids],float))

def oracle(a,st=STRATA,alpha=.05,finite=False,labels=None,reference=None):
    '''a has axes wall, policy, context. Estimate the gap from an oracle to
    the best constant policy, or to one fixed reference. Equal context weights.
    min over baselines takes place inside the max over oracle schedules.
    '''
    n,p,k=a.shape
    assert n==len(st) and k<=4
    references=np.arange(p) if reference is None else np.array([int(reference)])
    b=len(references)
    mu=a.mean(0)
    selects=np.array(list(it.product(range(p),repeat=k)))
    opt=mu.argmax(0)
    best=mu.mean(1)[references].argmax()
    direct=mu.max(0).mean()-mu[references[best]].mean()
    diff=np.zeros((len(selects),b,p,k))
    for j in range(k):diff[np.arange(len(selects)),:,selects[:,j],j]=1./k
    diff[:,np.arange(b),references,:]-=1./k
    v=diff.reshape(-1,p*k)
    point=v@mu.ravel()
    # U(a,b) is a pointwise upper confidence limit.
    cov,df=covariance_by_stratum(a,st)
    parts=np.column_stack([np.einsum('ij,ij->i',v@c,v).clip(min=0) for c in cov])
    var=parts.sum(1)
    degrees=var**2/np.maximum(1e-120,(parts**2/df[None,:]).sum(1))
    bound=point+student.ppf(1-alpha/b,np.where(var>1.e-24,degrees,np.inf))*np.sqrt(var)
    score=bound.reshape(-1,b).min(1)
    np.testing.assert_allclose(point.reshape(-1,b).min(1).max(),direct,atol=2e-11)
    result=dict(plugin=direct,winning_schedule=opt,common=int(references[best]),
                upper_t=score.max(),most_uncertain_schedule=selects[score.argmax()],
                contexts=k,candidates=p,labels=labels or list(range(p)),schedules=len(selects),
                alpha=alpha,n=n)
    if finite:
        # For independent bounded walls, Y_w in [-r,r]. For each deterministic
        # contrast, E prod(1-lambda Y_w) <= (1-lambda E Ybar)^n by AM-GM.
        # Invert Markov at alpha/b. Lambda is fixed from the changed fraction
        # of contexts and the unit (ranks), never the observed data.
        change=np.abs(v).sum(1)*.5
        keep=change>1.e-9
        lam=.13/np.sqrt(np.where(keep,change,1))
        assert np.all(lam*(3*change)<1)
        lim=np.zeros(len(point))
        x=a.reshape(n,-1)
        assert np.max(np.ptp(a,axis=1))<=3.00000001
        for j in range(0,len(v),128):
            sl=slice(j,j+128)
            L=lam[sl]
            val=x@v[sl].T
            logp=np.log1p(-L*val).mean(0)
            lim[sl]=-np.expm1(logp+np.log(alpha/b)/n)/L
        lim[~keep]=0.
        result['upper_bounded']=lim.reshape(-1,b).min(1).max()
    return result

def heldout(a,st=STRATA,fold=FOLD,what=None):
    '''Freeze a context-specific and a common choice on the training half.
    Never choose a new best response on the validation walls for this contrast.
    '''
    if what is None:what=a
    p,k=a.shape[1:]
    rows=[]
    for mask in [~fold,fold]:
        train=what[mask].mean(0)
        sel=train.argmax(0)
        base=int(train.mean(1).argmax())
        sample=sample_gain(a[~mask],sel,base)
        rows.append(dict(choice=sel,base=base,estimated=stats(sample,st[~mask])))
    return dict(splits=rows,crossfit_descriptive=float(np.mean([z['estimated']['mean'] for z in rows])))

def support_ci(a,st,alpha=.05):
    '''Confidence limits for the range over the p programs of a contrast.
    Range upper = maximum of pointwise upper limits (unknown but fixed true extremizer).
    Lower uses a Bonferroni correction over ordered pairs.
    '''
    p=a.shape[1]
    i,j=np.array(list(it.permutations(range(p),2))).T
    u=stats(a[:,i]-a[:,j],st,alpha=2*alpha)
    l=stats(a[:,i]-a[:,j],st,alpha=2*alpha/(p*(p-1)))
    pos=u['mean'].argmax()
    return dict(span=u['mean'].max(),selected=[int(i[pos]),int(j[pos])],
                U=u['hi'].max(),L=max(0.,l['lo'].max()))

def binary(a,b,st=STRATA,finite=False):
    x=np.stack([a,b],2)
    v=oracle(x,st,finite=finite)
    g=support_ci(a-b,st)
    assert v['plugin']<=g['span']/4+1e-10
    return dict(J=v,Gamma=g,policy_differences=stats(a-b,st))
