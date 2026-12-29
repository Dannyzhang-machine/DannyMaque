"""Two different uses of a longer schedule.

1. Same criterion: probability that the candidate has the better sum of original
   ranks over K independent *paired wall blocks* (four rotations per policy).
2. New criterion: freeze play, add K final scores, then rank the four policies.
   The second analysis never supplies evidence that the first objective improves.
"""
from common8 import *
from diagnostics8 import qstat, Hproj, gap, linear_prediction
from scipy.fft import rfft,irfft,next_fast_len

def probability(p,k):
    # p on -12,...,12. Numerical convolution of the fitted empirical categorical law.
    length=next_fast_len(24*k+1)
    q=irfft(rfft(p,length)**k,length)
    n=12*k
    assert q.min()>-1e-10 and abs(q.sum()-1)<1e-10
    prob=q[n+1:].sum()+.5*q[n]
    prev=irfft(rfft(p,length)**(k-1),length) if k>1 else np.array([1.])
    # Gradient of the plug-in probability with respect to the 25 masses.
    cut=12*(k-1)-np.arange(-12,13)
    grad=np.array([k*(1. if c<0 else (0. if c>=len(prev) else prev[c+1:].sum()+.5*prev[c])) for c in cut])
    return prob,grad
def law(f):
    assert f.shape[0]==N
    assert np.min(f)>=-12 and np.max(f)<=12 and np.all(f==np.rint(f))
    indices=(f+12).astype(int)
    m=np.stack([np.bincount(x,minlength=25)/N for x in indices.T])
    within=f.var(0,ddof=1).mean()/16
    z=f/4
    c=qstat(z-z.mean(1,keepdims=True),fold=FOLD)
    out=dict(gain=stats(z.mean(1)),mean_wall_sd=np.sqrt(within),
             between_variance_corrected=c,distribution=m)
    for k in [1,25,100,500,1000]:
        fixed=[]
        influences=[]
        for j,p in enumerate(m):
            q,grad=probability(p,k)
            fixed.append(q)
            influences.append(grad[indices[:,j]])
        new,grad=probability(m.mean(0),k)
        f_inf=np.mean(influences,0)
        new_inf=grad[indices].mean(1)
        out[str(k)]=dict(fixed_by_table=fixed,fixed=np.mean(fixed),redraw=new,
                     fixed_se=stats(f_inf)['se'],redraw_se=stats(new_inf)['se'],
                     difference_se=stats(new_inf-f_inf)['se'])
    # Disjoint blocks within each simulated partition. The following estimates
    # reuse the same walls: the number of independent units never exceeds N.
    rng=np.random.default_rng(2209041)
    sanity={}
    for k in [1,25,100,500,1000]:
        x=[]
        for rep in range(1 if k==1 else 500):
            ix=rng.permutation(N)[:N//k*k]
            sel=rng.integers(f.shape[1],size=len(ix))
            fixed=f[ix].reshape(-1,k,f.shape[1]).sum(1)
            redraw=f[ix,sel].reshape(-1,k).sum(1)
            x.append([.5+.5*np.sign(a).mean() for a in [fixed,redraw]])
        sanity[str(k)]=np.mean(x,0)
    out['without_replacement_check']=sanity
    return out

def rerank(scores,original):
    # Each series keeps one initial focal seat. Report the average over four
    # seats. A mixed table can change the relative position of a rival between
    # walls. Reorder the rivals by policy before adding their scores. On a
    # homogeneous table the three clones are identified by their relative seat.
    rng=np.random.default_rng(2612174)
    base=scores.astype(np.int32)-25000
    order=np.argsort(GRID1[BLOCK],axis=2,kind='stable')
    np.testing.assert_array_equal(np.take_along_axis(GRID1[BLOCK],order,axis=2),
                                  np.broadcast_to(np.array(first.T),order.shape))
    base[...,1:]=np.take_along_axis(base[...,1:],order[:,None,:,None,:],axis=-1)
    assert (base.sum(-1)==0).all()
    out={}
    for k in [1,4,16,50,100]:
        assert N%k==0
        vals=[]
        for _ in range(1 if k==1 else 24):
            ix=rng.permutation(N)
            pts=base[ix].reshape(N//k,k,6,8,4,4).sum(1)
            y=.5*np.sign(pts[...,0,None]-pts[...,1:]).sum(-1)
            vals.append(y.mean((0,3)))
        m=np.mean(vals,0)
        h,d=m[:,:4],m[:,4:]
        hc=Hproj(h)
        mm=d-d.mean(0)
        d0=mm.mean(1,keepdims=True)
        out[str(k)]=dict(raw_plateau_at_neutral=np.sqrt((d**2).mean()),
                 measured_mixed_means=m,range_common_mean=np.ptp(d0),
                 residual_within_D=np.sqrt(((mm-d0)**2).mean()),
                 residual_from_H=np.sqrt(((d-hc)**2).mean()),
                 best_labels=d.argmax(0),baseline_adaptive=d.max(0).mean()-d.mean(1).max(),
                 directions={name:d[j].mean()-d[i].mean() for name,(i,j) in TARGETS.items()})
    out['k1_max_tie_change']=np.max(abs(out['1']['measured_mixed_means']-original.mean(0)))
    return out

def validation():
    for k in (1,10,100,1000):
        p=np.zeros(25);p[11]=p[13]=.5
        assert abs(probability(p,k)[0]-.5)<1e-12
        p=np.zeros(25);p[13]=1
        assert abs(probability(p,k)[0]-1)<1e-12
    rng=np.random.default_rng(2222)
    for k in (1,5,25):
        p=rng.dirichlet(np.ones(25))
        d,g=probability(p,k)
        q=np.eye(25)[7]-np.eye(25)[8]
        df=(probability(p+1.e-6*q,k)[0]-probability(p-1.e-6*q,k)[0])/2.e-6
        np.testing.assert_allclose(df,g@q,atol=1e-7)
    # If rival types, but not relative seats, have constant scores then
    # averaging their series ranks should not depend on the horizon.
    sc=np.zeros((N,6,8,4,4),np.int32)+25000
    constant=np.array([-500,-200,100,400])
    sc[...,1:]+=constant[GRID1[BLOCK,None,:,None,:]]
    sc[...,0]=100000-sc[...,1:].sum(-1)
    ori=.5*np.sign(sc[...,0,None]-sc[...,1:]).sum(-1).mean(-1)
    vals=rerank(sc,ori)
    for k in (1,4,16,50,100):
        np.testing.assert_allclose(vals[str(k)]['measured_mixed_means'],ori.mean(0))
    return True
def run():
    validation()
    sc,r=load()
    x=measures(sc,r)['rank']
    out={}
    for name,(i,j) in TARGETS.items():
        out[name]=dict(D=law(4*(x[:,j,4:]-x[:,i,4:])),H=law(4*(x[:,j,:4]-x[:,i,:4])))
    out['points']=rerank(sc,x)
    tofile('horizons.json',out)
    print('Valid. Half-tie chances by lengths (mixed, fixed table)')
    for target in TARGETS: print(target,[out[target]['D'][str(k)]['fixed'] for k in [1,25,100,500,1000]])
if __name__=='__main__':run()
