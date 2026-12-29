"""Estimate value of consulting history from the initial table.
Only the two frozen readers supply fitting targets. No concealed labels used
for choosing the formula on the development matches. Split at hanchan level.
"""
from value_inputs import V,np,read
from scipy.optimize import minimize_scalar
def partition(d):
    rng=np.random.default_rng(27541)
    fold=np.full(1030,-1)
    for group in (True,False):
        ix=np.unique(d.g[d.sel==group])
        fold[rng.permutation(ix)]=np.arange(len(ix))%5
    assert (fold>=0).all()
    return fold[d.g]
def state(d):
    i=np.arange(len(d.g));r=d.R0;g=d.gap[:,1:]
    avg=(r*d.legal).sum(1)/d.legal.sum(1)
    ratio=(r[:,0]+r[:,1])/2
    revision=r-d.R1
    z=revision[:,1:]-revision[:,:1]
    upside=np.maximum(0,(z-g).max(1))
    assert np.allclose(upside,d.ev[i,d.move]-d.R1[i,d.move]-d.ev[:,0]+d.R1[:,0])
    return avg,ratio,g,upside
def score(kind,h,s,b):
    u=h/np.maximum(s[:,None],1.e-10)
    if kind=='first':return s*np.exp(-u[:,0]/b)
    z=np.exp(-u/b)
    if kind=='log':return s*np.log1p(z.sum(1))
    if kind=='max':return s*z.max(1)
    if kind=='sum':return s*z.sum(1)
def fit(kind,h,s,q):
    def func(b,estimate=False):
        v=score(kind,h,s,b)
        a=(v@q)/(v@v)
        if estimate:return a
        return np.mean((q-a*v)**2)
    b=minimize_scalar(func,bounds=(.015,3),method='bounded',options=dict(xatol=.0005)).x
    return func(b,True),b
def explore():
    d=read();fo=partition(d);m=fo>0
    avg,pair,h,q=state(d)
    w=d.legal;r=d.R0
    ris=dict(mean=avg,pair=pair,old=r[:,0],second=r[:,1],rms=np.sqrt((r*r*w).sum(1)/w.sum(1)),blend=(avg+pair)/2)
    print('development',m.sum(),q[m].mean())
    for name,s in ris.items():
        for typ in ['first','log','sum']:
            a,b=fit(typ,h[m],s[m],q[m])
            pred=a*score(typ,h[m],s[m],b)
            print(name,typ,'a,b,mean,sd,cor,predicted R2',np.round([a,b,pred.mean(),pred.std(),np.corrcoef(pred,q[m])[0,1],1-np.mean((q[m]-pred)**2)/np.var(q[m])],4))
    for name in ['mean','pair']:
        s=ris[name]
        print('scaled',name)
        for minr,maxr in [(0,1e7),(0,30),(30,150),(150,1e7)]:
            select=m&(s>=minr)&(s<maxr)
            ix=h[:,0]/s
            edges=[0,.05,.15,.3,.6,1,1.5,2,3,5,10,1e8]
            b=np.searchsorted(edges[1:],ix[select]).clip(max=len(edges)-2)
            counts=lambda x:np.bincount(b,weights=x[select],minlength=len(edges)-1)
            print(minr,maxr,'slope',np.round(counts(q)/np.maximum(1,counts(s)),3),'count',np.bincount(b))
    for tag,x in [('gap',h[:,0]),('risk',avg),('turn',d.t)]:
        print(tag)
        for ix in np.array_split(np.where(m)[0][np.argsort(x[m])],10):print('%.2f=%.1f'%(x[ix].mean(),q[ix].mean()),end=' ')
        print()
if __name__=='__main__':explore()
