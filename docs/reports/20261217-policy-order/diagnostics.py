"""Exploratory ordinal and cardinal diagnostics, independent of the fresh 9600 matches.
Use Python 3 + numpy + scipy. No ML model or raw log required.
"""
from pathlib import Path
from collections import defaultdict
from itertools import combinations
import json
import numpy as np
from scipy.optimize import isotonic_regression
from scipy.stats import t

from scipy.special import expit
from scipy.optimize import minimize
def btfit(m):
    # Composite marginal probability, fitted with equal directed cell weights.
    r=.5+m/3
    def fun(z):
        d=z[:,None]-z[None,:]
        u=expit(d)-r
        return (np.logaddexp(0,d)-r*d).sum(),u.sum(1)-u.sum(0)
    fit=minimize(fun,np.zeros(len(r)),jac=True,method="BFGS",tol=1.e-10)
    assert np.linalg.norm(fit.jac)<1.e-6
    return fit.x
def design(idx):
    w=np.eye(10)[idx]
    return (4./3*(w-w.mean(axis=1,keepdims=True))).reshape(-1,10)
def predict(beta,idx):
    t=beta[idx]
    return ((expit(t[:,:,None]-t[:,None,:])-.5).sum(-1)).ravel()

here=Path(__file__).resolve().parent
def ms(v): return float(np.mean(v**2))
def rms(v): return ms(v)**0.5
def interval(d):
    # All contrasts for one wall are averaged together first. Do not assume
    # that different seats, lineups or policy pairs are independent replicates.
    n=len(d)
    avg=float(np.mean(d))
    se=float(np.std(d,ddof=1)/np.sqrt(n))
    radius=t.ppf(.975,n-1)*se
    return dict(mean=avg,se=se,ci95=[avg-radius,avg+radius],n_walls=n)

def read():
    with np.load(here/'lineups.npz') as d:
        lines=d['lineups'].tolist()
        ranks=d['ranks'].transpose(1,0,2,3)
    assert ranks.shape==(600,67,4,4)
    assert (np.sort(ranks,axis=-1)==np.arange(4)).all()
    with np.load(here/'ratings_input.npz') as v:
        strong=v['strong'].astype(float)
        full=v['original'].astype(float)
        names=v['names'].tolist()
    assert strong.shape==full.shape==(200,10,10)
    assert np.allclose(strong[:,:7,:7],full[:,:7,:7])
    # Only use the 90 non-diagonal cells. Self-play is zero in expectation.
    for r in strong,full:
        r[:,np.arange(10),np.arange(10)]=0
    K=np.array([[names.index(i) for i in row] for row in lines])
    return names,K,ranks,strong,full

def rating(m): return .5*(m.mean(-1)-m.mean(-2))
def homogeneous(V):
    mask=~np.eye(10,dtype=bool)
    m=V.mean(0)
    def test(tr,te):
        s=rating(tr)
        bt=btfit(tr)
        lin=np.subtract.outer(s,s)
        log=3*(expit(np.subtract.outer(bt,bt))-.5)
        return dict(linear=rms((te-lin)[mask]),BT=rms((te-log)[mask]),
                    same_order=bool((np.argsort(s)==np.argsort(bt)).all()))
    return dict(fitted=test(m,m),first100_to_last100=test(V[:100].mean(0),V[100:].mean(0)))

def calibration(ranks,ids,s):
    # A common nonparametric, monotone pairwise link with F(-d)=1-F(d).
    # Each training unit for the link is one pair at one mixed table.
    i,j=np.triu_indices(4,k=1)
    d=s[ids[:,i]]-s[ids[:,j]]
    assert (abs(d)>0).all()
    ahead=(ranks[:,:,:,i]<ranks[:,:,:,j]).mean((0,2))
    targ=(ahead-.5)*np.sign(d)
    xv,groups,cnt=np.unique(np.round(abs(d.ravel()),12),return_inverse=True,return_counts=True)
    yv=np.bincount(groups.ravel(),weights=targ.ravel())/cnt
    fit=np.clip(isotonic_regression(yv,weights=cnt).x,0.,.5)
    values=np.sign(d)*fit[groups.ravel()].reshape(d.shape)
    alpha=float(np.sum(targ*abs(d)/3)/np.sum((d/3)**2))
    pred=np.zeros_like(ids,dtype=float)
    for col,(a,b) in enumerate(zip(i,j)):
        pred[:,a]+=values[:,col]
        pred[:,b]-=values[:,col]
    return pred.ravel(),alpha,int(len(np.unique(fit)))

def predict_error(pred,test):
    # Condition on the earlier fit. The per-wall difference in squared losses
    # equals the difference evaluated on the vector of empirical means when averaged.
    y=test.mean(0)
    delta=2*test@pred/len(pred)-ms(pred)
    return dict(rmse=rms(y-pred),mse_reduction_fraction=1-ms(y-pred)/ms(y),
                mse_reduction=interval(delta))

def conditional_mse_change(p1,p2,test):
    return interval(2*test@(p2-p1)/len(p1)-ms(p2)+ms(p1))

def projections(Y,X,S):
    # Fit mixed-table ratings by projection. Decompose the mean squared error
    # exactly, separating score miscalibration from lack of additive fit within
    # the 48 tables. Subtract tr[Cov(sample mean)] / 192 from each component.
    # The first 200 mixed walls also supplied the homogeneous ratings.
    inv=np.linalg.pinv(X)
    rating_w=Y@inv.T
    Z=rating_w@X.T
    U=S@X.T
    def parts(A,B=None):
        D=A.mean(0)
        noise=A.var(0,ddof=1).mean()/len(A)
        if B is not None:
            D=D-B.mean(0)
            sub=A[:len(B)]
            cov=((sub-sub.mean(0))*(B-B.mean(0))).sum(0)/(len(B)-1)
            noise+=B.var(0,ddof=1).mean()/len(B)-2*cov.mean()/len(A)
        corrected=ms(D)-noise
        return {'raw_mse':ms(D),'sampling_mse':noise,'corrected_mse':corrected,
                'rms_if_positive':np.sqrt(max(0,corrected))}
    out=dict(total_signal=parts(Y), common_rating=parts(Z), residual_within_mixed=parts(Y-Z),
             rating_change=parts(Z,U),full_residual=parts(Y,U))
    for attr in ['raw_mse','sampling_mse','corrected_mse']:
        np.testing.assert_allclose(out['full_residual'][attr],out['rating_change'][attr]+out['residual_within_mixed'][attr])
    out['exploratory_signal_ratio']=out['common_rating']['corrected_mse']/out['total_signal']['corrected_mse']
    # Independent split cross products as a sensitivity diagnostic.
    cross=lambda A:np.mean(A[:300].mean(0)*A[300:].mean(0))
    out['two_batch_ratio']=cross(Z)/cross(Y)
    out['mixed_ratings']=rating_w.mean(0).tolist()
    out['mixed_split1']=rating_w[:300].mean(0).tolist()
    out['mixed_split2']=rating_w[300:].mean(0).tolist()
    # Assess uncertainty in the variance ratio using a leave-one-wall-out
    # linearization. Descriptive only, the quadratic near-zero component
    # can be degenerate. No CI on a maximum or a claim of equivalence.
    def jackknife_q(A):
        N=len(A)
        return np.mean((A.sum(0)-A)**2-(np.sum(A*A,axis=0)-A*A),axis=1)/((N-1)*(N-2))
    JK=jackknife_q(Z)/jackknife_q(Y)
    out['ratio_jackknife_se_diagnostic']=JK.std()*np.sqrt(len(JK)-1)
    return out

def models(ranks,K,Y,V):
    X=design(K)
    s=rating(V.mean(0))
    p=X@s
    pb=predict(btfit(V.mean(0)),K)
    pav,c,steps=calibration(ranks[:300],K,s)
    # Fit to all the other 47 lineups in the first 300 walls.
    y=Y[:300].mean(0)
    loo=np.zeros_like(y)
    for k in range(48):
        select=np.arange(192)//4!=k
        loo[~select]=X[~select]@np.linalg.lstsq(X[select],y[select],rcond=None)[0]
    preds=dict(neutral=np.zeros_like(y),fixed_linear=p,BT=pb,linear_calibrated=c*p,
               monotone_calibrated=pav,leave_one_lineup_out=loo)
    out={k:predict_error(v,Y[300:]) for k,v in preds.items()}
    return dict(held_out=out,calibration_slope=c,monotone_levels=steps,
                fitted_s=s.tolist(),max_BT_minus_fixed=float(abs(pb-p).max()),
                pooled_descriptive=dict(linear=rms(Y.mean(0)-p),null=rms(Y.mean(0))),
                calibrated_linear_to_monotone_mse_reduction=conditional_mse_change(c*p,pav,Y[300:]),
                q_decomposition=projections(Y,X,rating(V)))

def matched(K,Y):
    # Seat order is cyclic starting just after the focal seat, not sorted.
    # Average duplicate rows if the same ordered matchup occurs twice.
    rows=defaultdict(lambda:defaultdict(list))
    for n,L in enumerate(K.tolist()):
        for j,i in enumerate(L):
            rows[tuple(L[j+1:]+L[:j])][i].append(4*n+j)
    out=defaultdict(list)
    for trio,tab in rows.items():
        for i,j in combinations(sorted(tab),2):
            left=Y[:,tab[i]].mean(1)
            right=Y[:,tab[j]].mean(1)
            out[(i,j)].append((trio,left-right))
    return out

def summary(orient,group):
    # Each distinct policy pair weighted equally, then equal weights for
    # all its available ordered opposing trios.
    vals=[]
    signs=[]
    perpair=[]
    for k,vs in group.items():
        gains=np.stack([o[1] for o in vs],axis=1)[300:]
        gains=gains*np.array(orient[k])
        vals.append(gains.mean(1))
        signs.extend(np.sign(gains.mean(0)))
        perpair.append(np.sign(vals[-1].mean()))
    def counts(x):
        s=np.asarray(x)
        return [int((s>0).sum()),int((s==0).sum()),int((s<0).sum())]
    return dict(pairs=len(vals),cells=len(signs),sign_counts_positive_tied_negative=counts(signs),
                pair_mean_sign_counts=counts(perpair),high_minus_low=interval(np.mean(vals,0)))

def compare_order(K,Y,s,names):
    # The experiment froze one rating per policy before the second batch.
    # An alternative, fit within mixed matches, leaves out each test trio
    # and every original table with exactly those three opponents.
    X=design(K[:48])
    old=Y[:300,:192].mean(0)
    result={}
    for n in [48,67]:
        g=matched(K[:n],Y)
        fixes={k:np.sign(s[k[0]]-s[k[1]]) for k in g}
        alt={}
        for k,vs in g.items():
            alt[k]=[]
            for tri,_ in vs:
                mask=np.repeat([not set(tri).issubset(row) for row in K[:48]],4)
                assert np.linalg.matrix_rank(X[mask])==9
                ss=np.linalg.lstsq(X[mask],old[mask],rcond=None)[0]
                alt[k].append(np.sign(ss[k[0]]-ss[k[1]]))
        result[str(n)]=dict(from_homogeneous=summary(fixes,g),mixed_refit_leave_trio_out=summary(alt,g))
    key=(names.index('it240'),names.index('rl_v1'))
    diff=defaultdict(list)
    for trio,z in g[key]:diff[tuple(sorted(trio))].append(z)
    pairs=np.stack([np.mean(v,axis=0) for v in diff.values()],axis=1)
    assert pairs.shape==(600,18)
    np.testing.assert_allclose(pairs.mean(),.02091435185185185)
    return result,pairs

def two_policy(g):
    # For each subset of trios consider using the old policy exactly there.
    # The true best subset is fixed but unknown. The max over the individual
    # upper limits covers the upper limit of that particular subset.
    n,m=g.shape
    mean=g.mean(0)
    cov=np.cov(g,rowvar=False,ddof=1)/n
    upper=[]
    for start in range(0,1<<m,2**14):
        masks=((np.arange(start,min(start+2**14,1<<m))[:,None]>>np.arange(m))&1)/m
        vals=-masks@mean
        std=np.maximum(0,((masks@cov)*masks).sum(axis=1))**.5
        upper.append(np.max(vals+t.ppf(.95,n-1)*std))
    net=((g[:200].mean(0)>=0).astype(int)-int(g[:200].mean()>=0))@g[200:].T/m
    corrected=mean.var()-np.trace(np.cov(g-g.mean(1,keepdims=True),rowvar=False,ddof=1)/n)/m
    return dict(gain=interval(g.mean(1)), raw_cost_of_always_using_refined=np.maximum(-mean,0.).mean(),
                upper_one_sided_95_conditional_approx=max(upper),held_out200_to400=interval(net),
                observed_between_trio_sd=mean.std(),corrected_variance=corrected,
                estimated_between_trio_sd=np.sqrt(max(corrected,0)),observed_range=[min(mean),max(mean)])

def source_order_test(V):
    # Leave out one opponent entirely. Cross-fit by splitting walls in half.
    # Test the rank difference for 36 substitutions facing 3 copies of that
    # excluded opponent. Do not treat these overlapping comparisons as iid.
    out=[]
    for train,test in [(V[:100],V[100:]),(V[100:],V[:100])]:
        values=[]
        for j in range(10):
            rest=np.delete(np.arange(10),j)
            w=rating(train.mean(0)[np.ix_(rest,rest)])
            hi=rest[np.argsort(-w)]
            v=test[:,hi,j]
            i,k=np.triu_indices(9,1)
            values.append(v[:,i]-v[:,k])
        out.append(interval(np.concatenate(values,axis=1).mean(1)))
    return out

def strong_resampling(Y,X,S,draws=10000):
    # Joint resampling of 600 wall identifiers and all 4 rotations; refit the
    # homogeneous and mixed scores. Scalar error tests hold policies fixed.
    inv=np.linalg.pinv(X)
    U=S@X.T
    Z=(Y@inv.T)@X.T
    u=U.mean(0)
    z=Z.mean(0)
    y=Y.mean(0)
    observed=np.array([ms(y-u),ms(z-u),ms(y-z)])
    null=[]
    rng=np.random.default_rng(20261217)
    for l in range(0,draws,250):
        w=rng.multinomial(600,np.full(600,1/600),size=min(250,draws-l))/600
        w1=w[:,:200]/w[:,:200].sum(axis=1,keepdims=True)
        dy=w@Y-y
        dz=w@Z-z
        du=w1@U-u
        null.append(np.column_stack([np.mean(r*r,axis=1) for r in (dy-du,dz-du,dy-dz)]))
    null=np.concatenate(null)
    return {key:dict(raw=np.sqrt(observed[i]),null_rms=np.sqrt(null[:,i].mean()),
                     descriptive_p=float((1+(null[:,i]>=observed[i]).sum())/(1+draws)))
            for i,key in enumerate(['total','change_in_ratings','within_mixed'])}

def run():
    names,K,ranks,V,full=read()
    Y=(1.5-ranks.mean(2)).reshape(600,-1)
    ordered,gain=compare_order(K,Y,rating(V.mean(0)),names)
    out=dict(names=names, original_homogeneous=homogeneous(full),strong_homogeneous=homogeneous(V),
             mixed=models(ranks[:,:48],K[:48],Y[:,:192],V),
             crossover=ordered,homogeneous_hold_out=source_order_test(V),two_policy=two_policy(gain),
             tests=strong_resampling(Y[:,:192],design(K[:48]),rating(V)))
    (here/'diagnostics.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(out,indent=1))

if __name__=='__main__':run()
