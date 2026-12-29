"""Empirical coverage of possible opponent/tile and discard outcomes. CPU, 3090.
Input is the per-game offline output aligned to Tenhou events, never summary tables.
"""
from hand_paths import *
V=D/'space_v1'
names=['L0','L0_bag','L1']
def collect():
    cfg=load(O/'config.json')
    verify=load(O/'sha256.json')
    assert sha(D/'test.tar')==cfg['archive_sha']==load(A/'matched.json')['archive']
    assert len(cfg['source_ids'])==len(verify)==1030
    ids=np.load(A/'events.npz')['views']
    d=np.load(A/'decisions.npz')
    out={}
    for g,u in enumerate(cfg['source_ids']):
        path=O/'raw'/('%05d.npz'%u)
        assert sha(path)==verify[path.name]
        with np.load(path) as z:
            for k in ['id','legal','pay','riichi','safe','waits','open_count','tenpai']+[l+'_'+k for k in ('any_ron','ron','waits','payment','tenpai') for l in names]:
                out.setdefault(k,[]).append(z[k])
    x={k:np.concatenate(v) for k,v in out.items()}
    assert (ids[:,0,2]==x['id'][:,1]).all() and (ids[:,0,3]==x['id'][:,2]).all()
    assert (x['id'][:,0]==np.array(cfg['source_ids'])[d['game']]).all()
    assert (ids[:,0,1]==x['id'][:,3]).all()
    assert (x['id'][:,7]==d['turn']).all()
    assert (d['bad']==(x['pay']>0).any(1).sum(1)).all()
    return x,d
def cache():
    V.mkdir(exist_ok=True)
    x,d=collect()
    game=d['game'];t=d['turn'];N=len(t);ix=np.arange(N)
    np.savez(V/'idx.npz',game=game,t=t,ri=x['riichi'].sum(1),op=(x['open_count']>0).sum(1),
             hand=d['hand'],actor=d['actor'],selected=d['selected'],nt=x['tenpai'].sum(1))
    # Rank within the current position. A tie occupies its whole rank interval.
    def ranks(key,legal,y,preds,amount=None):
        assert not np.any(y&~legal)
        i,j=np.nonzero(y)
        n=legal.sum(1)
        assert np.all(n[i]>0)
        lo=[];hi=[]
        for p in preds:
            before=[];end=[]
            for a in range(0,len(i),20000):
                ii=i[a:a+20000];jj=j[a:a+20000]
                z=p[ii];keep=legal[ii]
                val=p[ii,jj,None]
                before.append(((z>val)&keep).sum(1))
                end.append(((z>=val)&keep).sum(1))
            lo.append(np.concatenate(before));hi.append(np.concatenate(end))
        cnt=y.sum(1)
        assert np.all(np.array(hi)>np.array(lo))
        np.savez(V/(key+'.npz'),i=i,n=n,lo=np.array(lo,dtype='i2'),hi=np.array(hi,dtype='i2'),
                 w=amount[i,j] if amount is not None else np.ones(len(i)),cnt=cnt)
        print(key,len(i),n.mean(),n.max(),(cnt>0).sum(),flush=True)
    f=lambda a:a.reshape(N,-1)
    w=f(x['waits'])
    ranks('wait',np.ones_like(w),w,[f(x[l+'_waits']) for l in names])
    ranks('seat',np.ones_like(x['tenpai']),x['tenpai'],[x[l+'_tenpai'] for l in names])
    # Collapse red fives for ron possibilities. If both are present, keep
    # the ordinary five for the occurrence, no value weighting of duplicates.
    leg=x['legal'][:,:34].copy()
    five=[4,13,22]
    leg[:,five]|=x['legal'][:,34:]
    pay=x['pay'][:,:,:34].copy()
    for k,b in enumerate(five):
        pay[:,:,b]=np.where(x['legal'][:,b,None],pay[:,:,b],x['pay'][:,:,34+k])
    y=pay>0
    assert (y.any((1,2))==(d['bad']>0)).all()
    preds=[x[l+'_ron'][:,:,:34] for l in names]
    lg=np.broadcast_to(leg[:,None,:],y.shape)
    ranks('pair',f(lg),f(y),[f(p) for p in preds])
    assert not (y&x['safe']).any()
    ranks('nonown',f(lg&~x['safe']),f(y),[f(p) for p in preds])
    ranks('tile',leg,y.any(1),[x[l+'_any_ron'] for l in names])
    ranks('sum',leg,y.any(1),[p.sum(1) for p in preds])
    ranks('points',x['legal'],x['pay'].any(1),[(x[l+'_ron']*x[l+'_payment']).sum(1) for l in names],x['pay'].sum(1))
    # Diagnostic control within the same actual tenpai opponent. Collapse (s,j)
    # as separate risk menus after recording their parent for aggregation.
    i,j=np.nonzero(y.any(2))
    lo=[];hi=[]
    for p in preds:
        a,b,c=np.nonzero(y)
        z=p[a,b];val=p[a,b,c,None]
        lo.append(((z>val)&leg[a]).sum(1));hi.append(((z>=val)&leg[a]).sum(1))
    np.savez(V/'known.npz',i=a,n=leg.sum(1),lo=np.array(lo),hi=np.array(hi),w=np.ones(len(a)),cnt=y.sum((1,2)))
if __name__=='__main__':cache()
