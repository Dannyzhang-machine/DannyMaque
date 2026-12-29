"""Validation of the global response. All users of this file must keep all
choices in a match in a single fold. Bootstrap intervals for out-of-fold
summaries condition on the fitted folds; parameter SEs use game scores."""
from value_fit import nls,model,read,state,partition,V,np
from scipy.optimize import minimize_scalar
import json
d=read(); r,p,h,q=state(d)
gap=h[:,0];f=partition(d); y=d.y
G=1030;B=2500
rng=np.random.default_rng(17127)
W=np.zeros((B+1,G));W[0]=1
for group in [True,False]:
    idx=np.unique(d.g[d.sel==group])
    W[1:,idx]=rng.multinomial(len(idx),np.full(len(idx),1/len(idx)),size=B)
def boot(z):return W@np.bincount(d.g,weights=z,minlength=G)
def ci(a):return np.r_[a[0],np.quantile(a[1:],[.025,.975])].tolist()
def out(k,a):print(k,np.round(a,4).tolist(),flush=True)
def smooth(u,m,target):
    edges=np.unique(np.quantile(u[m],np.arange(1,40)/40))
    ix=np.searchsorted(edges,u)
    return (np.bincount(ix[m],weights=target[m])/np.bincount(ix[m]))[ix]
def bins(x,z,risk,mask,edges,fore):
    rows=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        ix=(x>=lo)&(x<hi)&mask
        if not ix.any():continue
        wt=boot(risk*ix)
        rows.append(dict(n=int(ix.sum()),lo=lo,hi=hi,x=np.average(x[ix],weights=risk[ix]),
            y=ci(boot(z*ix)/np.maximum(1e-10,wt)),pred=fore[ix].sum()/wt[0],
            risk=float(risk[ix].mean()),change=(d.move[ix]!=0).mean().item()))
    return rows
def evaluate():
    estimates=[];score=np.zeros_like(y);s=np.zeros_like(y)
    competing={k:np.zeros_like(y) for k in ['mean','turn','gap','risk','S','power','soft','after']}
    for j in range(5):
        m=f!=j;v=~m
        theta=nls(r,p,gap,y,m)
        a,b,w=theta
        estimates.append(theta.tolist())
        z=r*(1-w)+p*w
        s[v]=z[v]
        score[v]=model(r[v],p[v],gap[v],theta)
        competing['mean'][v]=y[m].mean()
        for k,u in [('turn',d.t),('gap',gap),('risk',r),('S',z)]:
            competing[k][v]=smooth(u,m,y)[v]
        # Alternative tail and multiple competitors. Fit to same realized target.
        for kind in ['power','soft']:
            u=(gap[m] if kind=='power' else h[m])/np.maximum(1.e-9,z[m] if kind=='power' else z[m,None])
            def curve(x,zz,uu):
                if kind=='power':return zz/(1+uu*x)**2
                return zz*np.log1p(np.exp(-uu*x).sum(1))
            def err(t,coef=False):
                v0=curve(t,z[m],u)
                c=(v0@y[m])/(v0@v0)
                if coef:return c
                return -c*(v0@y[m])/m.sum()
            t=minimize_scalar(err,bounds=(.1,12),method='bounded',options={'xatol':.002}).x
            uv=(gap[v] if kind=='power' else h[v])/np.maximum(1.e-9,z[v] if kind=='power' else z[v,None])
            competing[kind][v]=err(t,True)*curve(t,z[v],uv)
        competing['after'][v]=q[v]*((q[m]@y[m])/(q[m]@q[m]))
        out('fold'+str(j),[*theta,score[v].mean(),y[v].mean()])
    theta=nls(r,p,gap,y,np.ones_like(y,bool))
    a,b,w=theta
    out('global',theta)
    # Cluster sandwich covariance via the score and observed Hessian.
    def jac(th):
        al,be,wt=th
        z=np.maximum(1e-9,(1-wt)*r+wt*p)
        x=gap/z;e=np.exp(-be*x)
        return np.array([z*e,-al*z*x*e,al*e*(1+be*x)*(p-r)]).T
    def grad(th):return jac(th).T@(model(r,p,gap,th)-y)
    mat=np.array([(grad(theta+e)-grad(theta-e))/2e-5 for e in np.eye(3)*1e-5]).T
    gg=jac(theta)*(model(r,p,gap,theta)-y)[:,None]
    clusters=np.stack([np.bincount(d.g,weights=k,minlength=G) for k in gg.T],1)
    shift=(W-1)@clusters@np.linalg.inv(mat).T
    par=theta-shift
    pars=[ci(u) for u in par.T]+[ci(np.log(2)/par[:,1])]
    out('coef + half',pars)
    stats={}
    for tag,keep in [('first',f==0),('all',f>=0)]:
        n=boot(keep);total=boot(y*keep)
        gain=boot((2*y-score-competing['mean'])*(score-competing['mean'])*keep)/n
        mse=boot((y-competing['mean'])**2*keep)/n
        v=dict(n=int(keep.sum()),obs=ci(total/n),pred=ci(boot(score*keep)/n),
               mse_gain=ci(gain),r2=ci(gain/mse),vs={})
        out(tag,[v['obs'],v['pred'],v['mse_gain'],v['r2']])
        for k,z in competing.items():
            diff=boot((score-z)*(2*y-score-z)*keep)/n
            v['vs'][k]=ci(diff)
            out('vs '+k,ci(diff))
        v['top']=[]
        for k,z in [('formula',score),('S',s),('risk',r),('margin',gap)]:
            hi=keep&(z>=np.quantile(z[keep],.90))
            x=dict(key=k,share=ci(boot(y*hi)/total),obs=ci(boot(y*hi)/boot(hi)),pred=float(score[hi].mean()))
            v['top'].append(x)
            out('top '+k,[x['share'],x['obs']])
        lo=keep&(score<np.quantile(score[keep],.90))
        v['rest']=ci(boot(y*lo)/boot(lo))
        out('rest',v['rest'])
        stats[tag]=v
    edges=[0,.07,.15,.25,.38,.55,.75,1.,1.35,1.8,2.5,4,1.e12]
    ratio=gap/np.maximum(s,1.e-9)
    shape=bins(ratio,y,s,f>=0,edges,score)
    for t in shape:out('curve',[t['n'],t['x'],*t['y'],t['pred']])
    dec=np.quantile(score,[0,.5,.7,.8,.85,.9,.925,.95,.975,.99,1.]);dec[-1]+=1
    cal=bins(score,y,np.ones_like(s),f>=0,dec.tolist(),score)
    for t in cal:out('cal',[t['n'],t['x'],*t['y']])
    # Smoothest meaningful reference across the complete range, including ties.
    order=np.argsort(-score)
    order_frac=np.empty(len(score));order_frac[order]=np.arange(len(score))/len(score)
    curve=[]
    for v in [.01,.02,.05,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9,1]:
        m=order_frac<v
        curve.append([v,*ci(boot(y*m)/boot(y)),score[m].sum()/score.sum()])
    main=dict(n=len(d.g),games=G,theta=theta.tolist(),fits=estimates,pars=pars,summary=stats,
            change_rate=float((d.move>0).mean()),net=float(y.mean()),cal=cal,shape=shape,concentration=curve)
    (V/'law.json').write_text(json.dumps(main,indent=2,allow_nan=False))
    np.savez(V/'estimates.npz',fold=f,pred=score,s=s)
if __name__=='__main__':evaluate()
