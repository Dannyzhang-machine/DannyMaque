"""Orthogonal error accounting for whole rank matrices and balanced matches."""
from axis_common import *
import itertools as it
from scipy.stats import t as student
RANK=np.array([1.5,.5,-.5,-1.5])
LAST=np.array([.25,.25,.25,-.75])
FIRST=-LAST[::-1]
LAMBDA=18/7
RULES=dict(rank=RANK,last=RANK+LAMBDA*LAST,first=RANK+LAMBDA*FIRST,
           ends=RANK+LAMBDA*(LAST+FIRST)/2,extremes=2*(FIRST-LAST),
           last_only=LAST,first_only=FIRST)
def grade(k):return RULES[k]/RULES[k].std()
def parts(M):
    assert M.ndim==3 and M.shape[-1]==M.shape[-2]
    A=(M-M.transpose(0,2,1))*.5
    S=M-A
    s=A.mean(2)
    proj=s[:,:,None]-s[:,None,:]
    c=A-proj
    keep=~np.eye(M.shape[1],dtype=bool)
    sub=lambda x:x[:,keep]
    out={k:sub(x) for k,x in zip(['all','fit','res','even','curl','skew'],[M,proj,M-proj,S,c,A])}
    np.testing.assert_allclose((out['all']**2).mean(1),(out['fit']**2+out['even']**2+out['curl']**2).mean(1),atol=1e-10)
    return out
def standard(a,st):
    n=len(a)
    assert len(st)==n
    mu=a.mean(0)
    z=np.empty_like(a,dtype=float)
    for g in np.unique(st):
        subset=st==g
        v=a[subset]
        z[subset]=(v-v.mean(0))*np.sqrt(len(v)/(len(v)-1))/n
    return mu,z
def ci(a,st,alpha=.05):
    n=len(a)
    v=[];df=[]
    for g in np.unique(st):
        x=a[st==g]
        v.append(x.var(0,ddof=1)*len(x)/n**2)
        df.append(len(x)-1)
    v=np.stack(v)
    df=np.array(df).reshape(len(df),*([1]*(a.ndim-1)))
    m=a.mean(0);se=v.sum(0)**.5
    deg=np.where(se>0,se**4/np.maximum(1e-115,(v*v/df).sum(0)),np.inf)
    rad=student.isf(alpha/2,deg)*se
    return dict(mean=m,se=se,lo=m-rad,hi=m+rad,alpha=alpha)
def energy(terms,st):
    """Sum of signed squared population means, trace-corrected. Each term is
    (coefficient, [wall,vector]). Estimate sampling spread, retaining the
    quadratic component. A plug-in SE using the raw means is deliberately
    conservative near zero, and the interval is only a sensitivity diagnostic.
    """
    n=len(st)
    vectors=[];s=[];raw=0;bias=0;cross=0
    x1=np.zeros(n,dtype=bool)
    for h in np.unique(st):x1[np.flatnonzero(st==h)[::2]]=True
    for c,a in terms:
        a=a.reshape(n,-1)
        m,z=standard(a,st)
        d=len(m)
        raw+=c*(m@m)/d
        bias+=c*(z*z).sum()/d
        cross+=c*np.mean(a[x1].mean(0)*a[~x1].mean(0))
        vectors.append(z);s.append(np.full(d,c/d))
    Z=np.column_stack(vectors)
    b=np.concatenate(s)
    mu=np.concatenate([a.reshape(n,-1).mean(0) for _,a in terms])
    cov=Z.T@Z
    first=4*((Z@(b*mu))**2).sum()
    second=2*((cov**2)*np.outer(b,b)).sum()
    assert second>=-1.e-11
    se=np.sqrt(max(0,first+second))
    cor=raw-bias
    return dict(raw_sq=raw,noise_sq=bias,adjusted_sq=cor,cross_sq=cross,plug_se=se,
                lo=cor-1.96*se,hi=cor+1.96*se,sqrt_if_positive=np.sqrt(cor) if cor>0 else None)
def direction(a,reference,st,alpha=.05):
    scale=np.sqrt(np.mean(reference**2))
    assert scale>0
    return ci((a*reference).mean(1)/scale,st,alpha=alpha)
def energy_table(ms,st):
    ps={k:parts(v) for k,v in ms.items()}
    out={}
    for key,m in ps.items():
        output={i:energy([(1,z)],st) for i,z in m.items()}
        for w in ('raw_sq','noise_sq','adjusted_sq','cross_sq'):
            np.testing.assert_allclose(output['res'][w],output['even'][w]+output['curl'][w],atol=1e-10)
        out[key]=output
    diff={}
    for a,b in [('last','rank'),('last','first'),('last','ends'),('first','ends'),('ends','rank')]:
        diff[a+'-'+b]={k:energy([(1,ps[a][k]),(-1,ps[b][k])],st) for k in ['fit','res','even','curl']}
    return dict(rules=out,contrasts=diff)
def from_old():
    old=HOME.parents[1]/'paper/analysis/contrasts.npz'
    if not old.is_file():old=HOME/'contrasts.npz'
    with np.load(old,allow_pickle=False) as z:freq=z['finish_counts'].transpose(2,0,1,3)/4.
    assert freq.shape==(200,10,10,4)
    np.testing.assert_allclose(freq.sum(-1),1)
    return freq
def old_run():
    freq=from_old()
    results={}
    for n in [7,9,10]:
        data={k:freq[:,:n,:n]@grade(k) for k in RULES}
        results[str(n)]=energy_table(data,np.zeros(len(freq),int))
        print(n)
        for k,v in results[str(n)]['rules'].items():
            print(k,[round(v[i]['adjusted_sq']*1e6,2) for i in ['fit','res','even','curl']])
    save('historical_components.json',results)
if __name__=='__main__':old_run()
