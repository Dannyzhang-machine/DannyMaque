"""Diagnostics for an approximate law, not additional training of readers."""
from value_eval import *
from scipy.optimize import minimize
def extended(m):
    def fun(par,der=False):
        a,b,w,u,v=par
        z=np.maximum(r*(1-w)+p*w,1e-9)
        l=np.log(z/200)
        t=gap/z*np.exp(-v*l)
        f=a*z*np.exp(u*l-b*t)
        err=f-y
        grad=np.stack([f/a,-f*t,f*(1+u+(1+v)*b*t)*(p-r)/z,f*l,f*t*b*l],1)
        if der:return err[:,None]*grad
        return (m@((f-2*y)*f))/m.sum(),2*((m*err)@grad)/m.sum()
    opt=minimize(fun,[.35,2.2,.7,0,0],method='L-BFGS-B',jac=True,bounds=[(.001,2),(.2,10),(0,1),(-.6,.9),(-.6,.9)])
    x=opt.x; delta=np.eye(5)*1e-5
    mat=np.stack([(fun(x+h)[1]-fun(x-h)[1])/2e-5 for h in delta],1)*m.sum()/2
    sc=fun(x,True)
    drift=(W-1)@np.stack([np.bincount(d.g,weights=m*v,minlength=G) for v in sc.T],1)@np.linalg.inv(mat).T
    return [ci(c) for c in (x-drift).T]
def checks():
    base=np.load(V/'estimates.npz')
    pred=base['pred']; s=base['s']
    stats=dict(extended=extended(f>=0))
    out('extended',stats['extended'])
    k=d.legal
    old=np.where(k,d.ev-d.Rb,-np.inf)
    two=np.argpartition(-old,1,axis=1)[:,:2];i=np.arange(len(gap))[:,None]
    r2=(d.Rb*k).sum(1)/k.sum(1);p2=d.Rb[i,two].mean(1)
    g2=np.abs(np.diff(old[i,two],axis=1)).ravel()
    safe=np.load(V.parent/'paths_v1/decisions.npz')
    safedelta=(safe['regretsafe0']-safe['regretsafe2'])[~safe['fallback']]
    for name,r0,p0,g0,y0 in [('history',r,p,gap,y),('bag',r,p,gap,d.yb),('seq',r2,p2,g2,y-d.yb),('safety_target',r,p,gap,safedelta)]:
        coef=nls(r0,p0,g0,y0,f>=0);out(name,coef)
        stats[name]=dict(theta=coef.tolist())
    cut=pred>=np.quantile(pred,.90)
    def all_curve(imp):
        return ci(boot(imp*cut)/boot(imp))
    stats['same_rank']={name:all_curve(imp) for name,imp in [('bag',d.yb),('seq',y-d.yb),('all',y),('safe',safedelta),('switch',d.move!=0)]}
    print('top formula',stats['same_rank'])
    # Leave-one-match blocks are not independent after fitting. Cluster intervals here
    # are descriptive conditional on held-out predictions. Refit-free alternative.
    ref=np.zeros_like(y)
    for k in range(5):
        train=f!=k
        # risk-only baseline and smallest gap selection under same quota
        ref[~train]=smooth(gap,train,y)[~train]
    for nm,z in [('lowest_gap',-gap),('combined_risk',s),('risk',r),('gap_only_rank',ref),('fixed',model(r,p,gap,[.3,2,.5]))]:
        top=z>=np.quantile(z,.90)
        stats[nm]=dict(n=int(top.sum()),share=ci(boot(y*top)/boot(y)),excess=ci(boot(y*(cut.astype(int)-top))/boot(y)))
        print(nm,stats[nm])
    stats['safety_all']=ci(boot(safedelta)/boot(np.ones_like(y)))
    # Tests of the proposed drivers in matched folds. Prediction variance for each same-sized bin.
    stats['calibration_slope']=ci((boot((pred-pred.mean())*(y-y.mean())))/(boot((pred-pred.mean())**2)))
    print('slope',stats['calibration_slope'])
    stats['cost']=ci(boot((d.ev[:,0]-d.ev[np.arange(len(y)),d.move]))/boot(f>=0))
    # Direct estimate of conditional average net change for a lossless log-ratio axis.
    x=gap/s
    ed=[0,.06,.13,.22,.34,.50,.72,1.,1.4,2.,3.,5.,10.,1e14]
    stats['shown']=bins(x,y,s,f>=0,ed,pred)
    print('n',sum(z['n'] for z in stats['shown']))
    (V/'diagnostics.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
if __name__=='__main__':checks()
