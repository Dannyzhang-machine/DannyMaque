"""Paired whole-match inference with policy matching redone in every draw.
Comparison is along each fixed family of policies, not a global optimum."""
from river_scan import data,T,np,load,grid,fields
from river_sweep import V,sha
from pathlib import Path
import json
n,sel,z,a=data();B=2500
rng=np.random.default_rng(20261226);W=np.zeros((B+1,len(n))); W[0]=1
fold=np.zeros(len(n),int)
for s in (True,False):
    ix=np.flatnonzero(sel==s)
    W[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=B)
    fold[rng.permutation(ix)]=np.arange(len(ix))%5
ix=np.arange(len(W))
den=W@n
def ci(x):return [x[0].item(),*np.quantile(x[1:],[.025,.975]).tolist()]
def avg(y):return ((W@y.reshape(len(n),-1))/den[:,None]).reshape(len(W),*y.shape[1:])
def cross(x,t):
    hit=x>=t
    assert hit.any(-1).all() and not hit[:,0].any(),t
    j=hit.argmax(1);lo=x[ix,j-1];hi=x[ix,j]
    return j,(t-lo)/(hi-lo)
def match(s,t,k):
    sign=1 if k==0 else -1
    j,w=cross(sign*s[:,:,k],sign*t)
    return (1-w[:,None])*s[ix,j-1]+w[:,None]*s[ix,j]
def foldmatch(target,k):
    vals=[]
    for u in range(3):
        pair=np.zeros(2);bounds=[]
        for l in range(5):
            train=fold!=l
            tr=z[u][:,train,:2].sum(1)/n[train].sum()
            hit=tr[:,0]>=target if k==0 else tr[:,1]<=target
            j=hit.argmax()
            assert j>0
            w=(target-tr[j-1,k])/(tr[j,k]-tr[j-1,k])
            assert 0<=w<=1
            bounds.append([grid[j-1],grid[j],w])
            pair+=((1-w)*z[u,j-1,~train,:2]+w*z[u,j,~train,:2]).sum(0)
        vals.append(dict(obs=(pair/n.sum()).tolist(),mix=bounds))
    return vals
def stat():
    out=dict(replicates=B,seed=20261226,cost_grid=list(range(40,101)),sweep=[],crosscheck={})
    assert (n.sum(),len(n))==(437899,1030)
    conf=load(T/'config.json');assert np.allclose(conf['grid'],grid)
    prior=load(V/'review.json')
    # Audited reference: no risk, prior fixed weights and original three matches.
    refs=[1.,.8784098625183105,.7889037132263184]
    assert (a[:,0,:2]==a[0,0,:2]).all()
    np.testing.assert_allclose(a[:,:,0],a[:,0:1,0]+a[:,:,9]+a[:,:,10],atol=1e-8)
    np.testing.assert_allclose(a[:,:,1],a[:,:,11]+a[:,:,12])
    ref=[]
    for u,b in enumerate(refs):
        j=np.searchsorted(grid,b)
        np.testing.assert_allclose(a[u,j,[1,3,0]],prior['budget']['means'][u][:3])
        np.testing.assert_allclose(a[u,np.searchsorted(grid,1),[1,3,0]],prior['main']['means'][u][:3])
        np.testing.assert_allclose(a[3+u,np.searchsorted(grid,1),[1,3,0]],prior['genbutsu']['means'][u][:3])
        ref.append(avg(z[u,j]))
    ref=np.stack(ref,1)
    out['ref']={k:[ci(ref[:,u,j]) for u in range(3)] for j,k in enumerate(fields)}
    out['mechanism']={}
    for j,k in [(0,1),(1,2),(0,2)]:
        change=ref[:,j]-ref[:,k]
        out['mechanism'][str(j)+str(k)]={s:ci(change[:,m]) for m,s in enumerate(fields)}
        out['mechanism'][str(j)+str(k)]['share_safe']=ci(change[:,12]/change[:,1])
        print('decomposition',j,k,*[np.round(ci(change[:,m]),4) for m in [0,1,11,12,7,6]],flush=True)
    for subset in [0,3]:
        print('ordinary' if subset==0 else 'known safe',flush=True)
        cols=[0,1,2,11,12]
        means=[avg(z[u].transpose(1,0,2)[:,:,cols]) for u in range(subset,subset+3)]
        matched=np.stack([np.stack([match(s,c,0) for c in out['cost_grid']],1) for s in means],1)
        curves=matched[:,:,:,1];edges=[]
        for j,k in [(0,1),(1,2),(0,2)]:
            h=curves[:,j]-curves[:,k]
            sd=h[1:].std(0,ddof=1)
            edges.append((h,sd))
        # Simultaneous intervals across 61 budgets and all three contrasts.
        worst=np.max([np.max(np.abs((h[1:]-h[0])/sd),axis=1) for h,sd in edges],axis=0)
        q=float(np.quantile(worst,.95))
        sweep=dict(estimated=curves[0].tolist(),differences={},sim_q=q,reverse={},markers={})
        for (j,k),(h,sd) in zip([(0,1),(1,2),(0,2)],edges):
            cc=out['cost_grid']
            sweep['differences'][str(j)+str(k)]=dict(value=h[0].tolist(),low=(h[0]-sd*q).tolist(),high=(h[0]+sd*q).tolist(),avg=ci(h.mean(1)))
            print('contrast',j,k,'min/max',h[0].min(),h[0].max(),'sim low',min(h[0]-sd*q),'positive range',np.array(cc)[h[0]-sd*q>0][:4],np.array(cc)[h[0]-sd*q>0][-4:])
        for c in [40,45,46.63,50,55,60,70,80,90,100]:
            x=np.stack([match(s,c,0) for s in means],1);y=x[:,:,1]
            item=dict(loss=[ci(t) for t in y.T],delta=ci(y[:,0]-y[:,2]),relative=ci(1-y[:,2]/y[:,0]),
                      diff01=ci(y[:,0]-y[:,1]),diff12=ci(y[:,1]-y[:,2]),hit=[ci(t) for t in x[:,:,2].T],
                      original_bad=ci(x[:,0,3]-x[:,2,3]),original_safe=ci(x[:,0,4]-x[:,2,4]))
            sweep['markers'][str(c)]=item
            print('c',c,y[0].round(3),np.round(item['delta'],3))
        for goal in [40,45,50,55,60,65]:
            x=np.stack([match(s,goal,1) for s in means],1)[:,:,0]
            sweep['reverse'][str(goal)]=dict(cost=[ci(t) for t in x.T],delta=ci(x[:,0]-x[:,2]),diff01=ci(x[:,0]-x[:,1]),diff12=ci(x[:,1]-x[:,2]))
            print('loss',goal,x[0].round(3),np.round(ci(x[:,0]-x[:,2]),3))
        out['sweep'].append(sweep)
    for name,t,k in [('same_attack',46.63,0),('same_loss',50,1)]:
        out['crosscheck'][name]=foldmatch(t,k)
        print(name,[item['obs'] for item in out['crosscheck'][name]])
    out['levels']=conf['levels'];out['fields']=fields
    out['hashes']={p.name:sha(p) for p in [Path(__file__),T/'config.json',T/'means.npz',T/'source_size.npz',*sorted(T.glob('level*.npz'))]}
    (T/'tradeoff.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':stat()
