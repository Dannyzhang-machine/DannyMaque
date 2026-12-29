"""Averages, spread, identity tests and modeling comparisons in a paired panel."""
import numpy as np
from scipy.optimize import linprog, isotonic_regression
from scipy.stats import t as student
from itertools import combinations, product
from common8 import *

def Hproj(x):
    return np.stack([x[...,[a,b,c]].mean(-1) for a,b,c in TH],axis=-1)

def linear_prediction(h):
    return h.mean(-1,keepdims=True)+Hproj(h.mean(-2,keepdims=True))-h.mean(axis=(-1,-2),keepdims=True)

def gap(a):
    return np.stack([a[:,j]-a[:,i] for i,j in PAIRS],1)

def qstat(a,st=STRATA,fold=None):
    '''Estimate squared norm of the expected vector with analytic bias correction.
    Report negative squared estimates. Do not infer an absence of structure from truncation.
    The raw norm + a one-direction standard error is an approximate upper limit:
    conditional on the true mean direction its estimated projection is no larger
    than the observed norm and its standard error is bounded by the top eigenvalue.
    '''
    y=a.reshape(len(a),-1)
    m,c=moments(y,st)
    dim=len(m)
    raw2=m@m/dim
    bias=c.trace()/dim
    corr=raw2-bias
    spec=np.linalg.eigvalsh(c)
    out=dict(raw_rms=np.sqrt(raw2),sampling_rms=np.sqrt(bias),corrected_sq=corr,
             corrected_rms=np.sqrt(max(corr,0.)),upper_norm95=np.sqrt(raw2)+norm.ppf(.95)*np.sqrt(max(0.,spec[-1])/dim))
    if fold is not None:
        out['independent_cross_product']=np.mean(y[fold].mean(0)*y[~fold].mean(0))
    return out

def pairs_and_design(a,st=STRATA):
    '''a: [wall,focal,trio].'''
    h=a[:,:,:4]; d=a[:,:,4:]
    expected=Hproj(h)
    err=d-expected
    H=h.mean(2)
    D=d.mean(2)
    aims={}
    for label,(i,j) in TARGETS.items():
        g=a[:,j]-a[:,i]
        w=g[:,4:]
        pred=Hproj(g[:,:4])
        delta=w-pred
        targets=np.column_stack([w.mean(1),delta.mean(1)])
        aims[label]=dict(mat=stats(g,st),hom=stats(g[:,:4].mean(1),st),
                mix=stats(w.mean(1),st),excess=stats(delta.mean(1),st),
                budgets4=stats(targets,st,alpha=.05/4),by_trio=stats(delta,st),
                gain_hetero_mixed=qstat(w-w.mean(1,keepdims=True),st),
                gain_hetero_hom=qstat(g[:,:4]-g[:,:4].mean(1,keepdims=True),st),
                deviation_rms=qstat(delta,st),
                target_extra=stats(g[:,0]-g[:,1:4].mean(1),st))
    gauges=dict(hom_effect=qstat(gap(h)-gap(h).mean(-1,keepdims=True),st),
         mixed_effect=qstat(gap(d)-gap(d).mean(-1,keepdims=True),st),
         full_mixed_diff=qstat(gap(err),st),common_shift=qstat(gap(err).mean(-1),st),
         within_mixed_diff=qstat(gap(err)-gap(err).mean(-1,keepdims=True),st))
    lin=linear_prediction(h)
    return dict(targets=aims,quantities=gauges,seat_mean=stats(a,st),
          common_level=stats(np.stack([H,D,D-H],axis=-1),st),
          tied_linear=qstat(d-lin,st),hspecific=qstat(d-expected,st),neutral=qstat(d,st),
          cross_gain_linear=qstat(gap(d-lin),st),cross_gain_hspecific=qstat(gap(d-expected),st))

def composition_safety(a):
    '''Simultaneous box for every directed pairwise substitution at the 8 fixed tables.
    Post-selection extrema (range, regret, interval violations) are descriptive without limits.
    '''
    data=gap(a)
    ci=max_t(data,draws=20000)
    l,m,h=(ci[k].reshape(15,8) for k in ['lo','estimate','hi'])
    def extrema(z,operation):
        return float(max(operation(z*t) for t in (1,-1)))
    def violation(left,right):
        return max(0.,float(max(np.max(left[:,j+4]-right[:,tri].max(1))
                             for j,tri in enumerate(TH))))
    def bounds(lo,hi):
        return max(violation(lo,hi),violation(-hi,-lo))
    v=gap(a[:,:,4:]-Hproj(a[:,:,:4]))
    residual=max_t(v,draws=20000)
    worst=np.abs(residual['estimate']).argmax()
    return dict(pairs=PAIRS,estimate=m,half=ci['half_width'].reshape(15,8),critical=ci['q'],
        envelope_defect=dict(raw=bounds(m,m),simultaneous_lo=bounds(l,h),simultaneous_hi=bounds(h,l)),
        max_change=dict(raw=np.ptp(m,axis=1).max(),simultaneous_lo=max(0.,np.max(l.max(1)-h.min(1))),
                        simultaneous_hi=np.max(h.max(1)-l.min(1))),
        average_defect=dict(raw=abs(residual['estimate'][worst]),worst_pair_index=int(worst//4),
                       worst_trio=TAB[4+int(worst%4)],half_widths=residual['half_width'].reshape(15,4),
                       estimates=residual['estimate'].reshape(15,4),critical=residual['q'],
                       simultaneous_lo=max(0.,np.max(np.abs(residual['estimate'])-residual['half_width'])),
                       simultaneous_hi=np.max(np.abs(residual['estimate'])+residual['half_width'])))
def circuits(X):
    # Extreme points of {z: z X=0, ||z||_1<=2}. Supports are minimal dependencies.
    paths=[]
    for n in range(2,min(len(X),np.linalg.matrix_rank(X)+1)+1):
        for s in combinations(range(len(X)),n):
            u=X[list(s)].T
            if np.linalg.matrix_rank(u)!=n-1:continue
            a=np.linalg.svd(u,full_matrices=True)[-1][-1]
            if np.min(abs(a))<1e-8:continue
            z=np.zeros(len(X))
            z[list(s)]=a*2/np.abs(a).sum()
            paths.append(z)
    z=np.stack(paths)
    np.testing.assert_allclose(z@X,0,atol=1e-9)
    np.testing.assert_allclose(z.clip(min=0).sum(1),1)
    np.testing.assert_allclose((-z).clip(min=0).sum(1),1)
    return z

def best_defect(g,X):
    # min ||g-Xb||_infinity. Arbitrary common offset is in col(X).
    n=len(g); r=X.shape[1]
    A=np.vstack([X,-X])
    res=linprog(np.r_[np.zeros(r),1.],A_ub=np.c_[A,-np.ones(2*n)],b_ub=np.r_[g,-g],
                bounds=[(None,None)]*r+[(0,None)],method='highs')
    assert res.success
    return res.fun

def marginal_law_sensitivity(a):
    x=np.vstack([np.eye(4),np.eye(4)[np.array(TH)].mean(1)])
    c=circuits(x)
    g=gap(a)
    values=g.mean(0)
    pred=values@c.T
    opt=np.abs(pred).max(1)
    primal=np.array([best_defect(row,x) for row in values])
    np.testing.assert_allclose(opt,2*primal,atol=1e-8)
    # A simultaneous lower limit and a pointwise-max upper limit (no simultaneous claim for the latter).
    q=[]
    for i in range(len(PAIRS)):
        z=g[:,i]@c.T
        sides=stats(z,STRATA,alpha=.1)
        low=stats(z,STRATA,alpha=.05/np.prod(pred.shape))
        where=np.argmax(np.abs(pred[i]))
        q.append(dict(observed=opt[i],P_minus_Q=c[where]*np.sign(pred[i,where]),
                      upper=np.maximum(sides['hi'],-sides['lo']).max(),
                      lower=max(0.,np.maximum(low['lo'],-low['hi']).max())))
    return dict(num_signed_pairs=len(c),pair_stats=q,primal=primal,
        max_observed=opt.max(),upper95=max(v['upper'] for v in q),lower95=max(v['lower'] for v in q))

def order_defect(v):
    # Optimize a total order of 6 candidates across fixed columns (small finite menu).
    from itertools import permutations
    i,j=np.triu_indices(len(v),1)
    def d(order):
        top=np.array(order)[i]; bot=np.array(order)[j]
        return max(0.,np.max(v[bot]-v[top]))
    loss,order=min((d(o),o) for o in permutations(range(len(v))))
    return dict(value=loss,order=list(order),common_worst=min(np.max(v.max(0)-row) for row in v))
def compare_models(a,st=STRATA,fold=FOLD):
    '''Plateau on the rank scale versus a genuinely additive calibration.
    Training walls disjoint, same labels across halves.'''
    from scipy.special import expit
    from scipy.optimize import minimize
    def bt(m):
        target=.5+m/3
        def fn(x):
            d=x[:6,None]-x[None,6:]
            grad=expit(d)-target
            return np.sum(np.logaddexp(0,d)-target*d),np.r_[grad.sum(1),-grad.sum(0)]
        sol=minimize(fn,np.zeros(10),jac=True,tol=1e-9)
        assert np.max(np.abs(sol.jac))<1e-6
        return 3*(expit(sol.x[:6,None]-sol.x[None,6:])-.5)
    out=[]
    for train_ix in [fold,~fold]:
        train=a[train_ix,:,:4].mean(0)
        test=a[~train_ix,:,4:]
        shift=train.mean(1,keepdims=True)+train.mean(0,keepdims=True)-train.mean()
        # Common-order model with separate monotone curves, one per homogeneous type.
        ids=np.argsort(train.mean(1),kind='stable')
        mono=np.empty_like(train)
        for j in range(4):mono[ids,j]=isotonic_regression(train[ids,j]).x
        choices={'neutral':np.zeros_like(train),'additive':shift,'logistic':bt(train),
                 'monotone':mono,'by_type':train}
        row={}
        for name,fit in choices.items():
            pr=Hproj(fit)
            raw=test-pr
            d=gap(raw)
            delta=(2*pr*test-pr**2).mean((1,2))
            predgain=gap(pr[None])[0]
            dtrue=gap(test)
            selected=np.sign(predgain)*dtrue
            row[name]=dict(raw_rmse=np.sqrt(np.mean(raw.mean(0)**2)),
                        sub_rmse=np.sqrt(np.mean(d.mean(0)**2)),
                        sub_mean_advantage=stats(selected.mean((1,2)),st[~train_ix]),
                        MSE_gain_over_neutral=stats(delta,st[~train_ix]),
                        fitted=pr)
        out.append(row)
    return out

def resample_check(a,B=10000,seed=261219):
    '''Stratified nonparametric bootstrap: all cells for a wall use identical weights.
    Test zero incremental composition error or zero interaction (not equivalence).
    '''
    x=gap(a)
    m=x.mean(0)
    rng=np.random.default_rng(seed)
    ids=groups_of(STRATA)
    mu=a.mean(0)
    def resid(g): return g[...,4:]-Hproj(g[...,:4])
    def interaction(g):return g-g.mean(axis=-1,keepdims=True)
    observed=[f(m) for f in [resid,interaction]]
    noise=[[],[]]
    fixed=[]
    for k in range(0,B,200):
        n=min(200,B-k)
        b=np.zeros((n,*mu.shape))
        for u in ids:
            w=rng.multinomial(len(u),[1/len(u)]*len(u),size=n)
            b+=(w@a[u].reshape(len(u),-1)).reshape(n,*mu.shape)/len(a)
        est=gap(b)
        fixed.append(np.stack([est[:,PAIRS.index((i,j)),4:].mean(1) for (i,j) in TARGETS.values()],1))
        for k2,f in enumerate([resid,interaction]):
            noise[k2].append(f(est-m))
    ans={}
    for obs,bs,name in zip(observed,noise,['composition','interaction']):
        b=np.concatenate(bs,axis=0)
        obsms=(obs**2).mean()
        std=b.std(0,ddof=1)
        d=np.max(np.abs(b)/std,axis=(1,2))
        c=np.quantile(d,.95)
        ans[name]=dict(observed_rms=obsms**.5,sampling_rms=np.sqrt((b**2).mean()),
                  descriptive_p=(1+((b**2).mean((1,2))>=obsms).sum())/(1+B),
                  critical=c,upper_max=np.max(abs(obs)+std*c),lower_max=max(0.,np.max(abs(obs)-std*c)))
    ans['secondary_ci']=np.quantile(np.concatenate(fixed),[.025,.975],axis=0)
    return ans
