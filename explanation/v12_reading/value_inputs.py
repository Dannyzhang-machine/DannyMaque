"""Assemble legal action menus aligned to the original A1 holdout. No CSV input."""
from hand_paths import A,O,load,sha,np
from hand_decisions import best
V=O.parent/'value_v1'
def assemble():
    cfg=load(O/'config.json');checks=load(O/'sha256.json')
    d=np.load(A/'decisions.npz')
    mask=~d['fallback'];g=d['game'][mask];n=len(g);ii=np.arange(n)
    assert cfg['gamma']==1 and n==437899 and len(np.unique(g))==1030
    keys=['legal','attack','win','risk','choice','id','pay','L0_tenpai','open_count','riichi','L0_ron','safe']
    data={k:[] for k in keys}
    for u in cfg['source_ids']:
        p=O/'raw'/('%05d.npz'%u)
        assert sha(p)==checks[p.name]
        with np.load(p) as z:
            use=~z['fallback']
            for k in keys:data[k].append(z[k][use])
    leg,ev,win,risk,choice,ids,pay,tp,op,ri,pr,safe=[np.concatenate(data.pop(k)) for k in keys]
    assert np.array_equal(ids[:,1],d['event'][mask]) and (ids[:,0]==np.array(cfg['source_ids'])[g]).all()
    assert np.array_equal(risk[:,3],pay.sum(1))
    ev=ev.astype('d');risk=risk.astype('d')
    for k in range(4):
        assert np.array_equal(best(ev-risk[:,k],leg,win),choice[:,k])
    order=np.lexsort((-win.astype(float),-np.where(leg,ev-risk[:,0],-np.inf)),axis=1)[:,:leg.sum(1).max()]
    def pick(x):return x[ii[:,None],order]
    legal=pick(leg);assert legal[:,1].all()
    R=[pick(risk[:,k]) for k in range(4)];A0=pick(ev)
    gap=A0[:,:1]-R[0][:,:1]-(A0-R[0]);gap[~legal]=np.inf
    scores=[];true=[];acts=[]
    for k in range(4):
        p=choice[:,k]
        true.append((ev-risk[:,3])[ii,p])
        acts.append(np.argmax(order==p[:,None],axis=1))
        scores.append((ev-risk[:,k])[ii,p])
    y=true[2]-true[0];new=acts[2]
    assert (acts[0]==0).all() and abs(y.mean()-9.35888)<1e-4
    extra=(pr.sum(1)>0)
    seat=pr.transpose(0,2,1)[ii[:,None],order]
    safe=safe[:,:,np.r_[np.arange(34),4,13,22]]
    r0s=pick(np.where(safe,0,pr).sum(1))
    out=dict(g=g,t=ids[:,7],sel=d['selected'][mask],sh=ids[:,8],ri=ri.sum(1),op=op.sum(1),
             tp=tp,seat=seat,ev=A0,legal=legal,order=order,win=pick(win),R0=R[0],R1=R[2],Rb=R[1],
             actual=R[3],gap=gap,y=y,move=new,bag=acts[1],yb=true[1]-true[0],oracle=true[3]-true[0])
    V.mkdir(exist_ok=True)
    np.savez(V/'menus.npz',**out)
def read():
    from types import SimpleNamespace
    return SimpleNamespace(**dict(np.load(V/'menus.npz')))
if __name__=='__main__':
    assemble()
    d=read();ii=np.arange(len(d.g));u=d.move
    delta=d.R0-d.R1;D=delta-delta[:,:1];S=(D-d.gap).max(1);G=d.gap[ii,u]
    assert np.allclose(S,D[ii,u]-G)
    print('value, predicted, mean gap paid',d.y.mean(),S.mean(),G.mean(),'rate',np.mean(u>0))
    print('predicted',np.quantile(S[S>0],[0,.1,.25,.5,.75,.9,.99,1]))
    print('which',np.bincount(u), 'net',np.bincount(u,weights=d.y)/len(u))
    print('risk, gap',np.quantile(np.c_[d.R0[:,0],d.R0[:,1],d.gap[:,1],d.t],[.1,.25,.5,.75,.9,.99],axis=0))
    print('net sensitivity to predicted post-gap and prior margin',np.linalg.lstsq(np.c_[S,G],d.y,rcond=None)[0])
    for x in [S,d.R0[:,0],d.R0[:,1],d.gap[:,1]]:
        idx=np.flatnonzero(x>0)
        print('sorted group size',len(idx))
        for h in np.array_split(idx[np.argsort(x[idx])],10):
            print(np.round([x[h].mean(),(u[h]>0).mean(),S[h].mean(),d.y[h].mean(),d.y[h].std()/np.sqrt(len(h))],3))
