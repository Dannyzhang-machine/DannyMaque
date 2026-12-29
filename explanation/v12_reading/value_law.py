"""Cross-fitting on whole matches. Primary model and richer candidates.
Stage one fits incremental advantage assessed by the informed reader.
Stage two calibrates a single scale to the raw paired outcome in training only.
"""
from value_surface import read,state,partition,score,fit,V,np
def pred(kind,h,s,q,y,mask):
    a,b=fit(kind,h[mask],s[mask],q[mask])
    p=a*score(kind,h,s,b)
    scale=y[mask].mean()/p[mask].mean()
    return p*scale, np.array([a*scale,b,a,scale])
def explore():
    d=read();f=partition(d)
    avg,pair,h,q=state(d)
    join=(pair+avg)/2
    m=f>0; y=d.y
    for name,s in [('average',avg),('blend',join)]:
        for kind in ['first','log']:
            pr,b=pred(kind,h,s,q,y,m)
            print('model',name,kind,'parameters',b,flush=True)
            print('squared improvement vs constant',(2*(y[m]-y[m].mean())@(pr[m]-pr[m].mean())-np.sum((pr[m]-pr[m].mean())**2))/sum(m),
                  'cal slope',np.cov(y[m],pr[m])[0,1]/np.var(pr[m]))
            print('pred, truth, naive se')
            for idx in np.array_split(np.where(m)[0][np.argsort(pr[m])],10)[-4:]:
                print(np.round([pr[idx].mean(),y[idx].mean(),y[idx].std()/np.sqrt(len(idx))],3))
        print('shape; ratio,mass,pred,truth,naive se')
        x=h[:,0]/s
        edges=np.r_[0,.05,.1,.2,.3,.5,.75,1,1.5,2,3,5,10,np.inf]
        for a,b in zip(edges[:-1],edges[1:]):
            ix=m&(x>=a)&(x<b);r=s[ix].mean()
            print(np.round([a,ix.sum(),r,q[ix].mean()/r,y[ix].mean()/r,y[ix].std()/np.sqrt(sum(ix))/r],4))
if __name__=='__main__':explore()
