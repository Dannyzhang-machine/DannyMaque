"""Log-score decomposition on actual claims. Each legal (opponent, tile) event
gets equal weight. A repeated red/normal choice counts once, seats stay separate.
The sampling interpretation is a uniform query over all decision-seat-tile
triples, conditional on a legal claim. No conditional-independence assumption.
"""
from space_coverage import V,np,groups,W,d
from information_space import collect,names
def prepare():
    x,data=collect()
    N=len(d.t)
    leg=x['legal'][:,:34].copy()
    five=[4,13,22]
    leg[:,five]|=x['legal'][:,34:]
    pay=x['pay'][:,:,:34].copy()
    for k,b in enumerate(five):
        pay[:,:,b]=np.where(x['legal'][:,b,None],pay[:,:,b],x['pay'][:,:,34+k])
    i,j,a=np.nonzero(pay>0)
    assert np.all(leg[i,a])
    cols=[]
    z=pay>0
    count=z.sum((1,2))
    byseat=z.sum(2)
    n=leg.sum(1)[i]
    loc=byseat[i,j]
    for tag in names:
        p=x[tag+'_ron'][:,:,:34].astype(float)*leg[:,None,:]
        assert (p[i,j,a]>0).all()
        m=p.sum(2)
        total=m.sum(1)
        # exact product: 1/s_ja = (1/s_j)(1/s_a|j)
        who=np.log(total[i]/m[i,j])
        tile=np.log(m[i,j]/p[i,j,a])
        assert np.allclose(who+tile,np.log(total[i]/p[i,j,a]))
        cols.append(np.column_stack([who,tile]))
    # Oracle uniform over actual positive cells, with a seat distribution proportional to #hits
    cols.append(np.column_stack([np.log(count[i]/loc),np.log(loc)]))
    cols.append(np.column_stack([np.full(len(i),np.log(3)),np.log(n)]))
    # Real-valued rank diagnostic defining exact expected length of a
    # sequential inspection. Events tied in score uniformly permuted.
    assert np.array_equal(i,np.load(V/'pair.npz')['i'])
    f=np.load(V/'pair.npz')
    b=np.load(V/'known.npz')
    joint=(f['hi']+f['lo']+1).T*.5
    own=(b['hi']+b['lo']+1).T*.5
    assert np.all(joint>=own)
    np.savez(V/'loss.npz',i=i,vals=np.stack(cols,1),n=n,loc=loc,c=count[i],
            rank=np.stack([joint-own,own],axis=2),ri=x['riichi'][i,j],p=pay[i,j,a])
def run():
    x=np.load(V/'loss.npz')
    i=x['i'];n=x['n'];g=d.game[i]
    raw=x['vals'];unif=raw[:,4];rank=x['rank']
    nseat=d.nt[i]
    ms=[(k,m[i]) for k,m in groups]
    for tag,mask in [('multi',nseat>1),('exact10',n==10),('onlyclaim',x['c']==1),('nochange',(x['c']==1)&(n==10)),('sole10',(nseat==1)&(n==10)),('bydecl',x['ri']),('nodecl',~x['ri'])]:
        for k,m in ms[16:20]:ms.append((tag+k,m&mask))
    mats={}
    measures={'base':np.ones(len(i)),'equal':1/x['c'],'amount':x['p']}
    for tag,w in measures.items():
        vals=[];ci=[];ranks=[];mix=[]
        for k,m in ms:
            weights=w[m].astype(float)
            y=np.average(raw[m],axis=0,weights=weights)
            z=np.average(rank[m],axis=0,weights=weights)
            r=np.average(np.stack([nseat>1,nseat,n,x['c'],x['ri']],1)[m],axis=0,weights=weights)
            vals.append(y);ranks.append(z);mix.append(r)
            if tag=='base':
                vec=raw[m].reshape(len(weights),-1)
                a=np.stack([np.bincount(g[m],weights=v,minlength=1030) for v in [weights,*vec.T]],1)
                h=W@a
                zz=(h[:,1:]/np.maximum(1,h[:,:1])).reshape(len(W),5,2)
                ci.append(zz)
        mats[tag]=np.array(vals); mats[tag+'_ranks']=np.array(ranks);mats[tag+'_mix']=np.array(mix)
        if tag=='base':mats['draws']=np.array(ci)
    mats['keys']=np.array([k for k,m in ms])
    mats['count']=np.array([m.sum() for k,m in ms])
    np.savez_compressed(V/'decomp.npz',**{k:v for k,v in mats.items() if k!='draws'})
    v=mats['draws']
    y=np.concatenate([v,v.sum(3,keepdims=True)],3)
    # Return aligned bootstrap draws for stage/within-hand and composition checks.
    ks=[z for z,(k,m) in enumerate(ms) if z>=16]
    np.savez_compressed(V/'bands.npz',keys=mats['keys'][ks],samples=y[ks].astype('f'))
    for n,(k,m) in enumerate(ms):
        if n<20 or k.startswith(('same','solo','exact10','multi')):
            v=mats['base'][n]
            print(k,int(m.sum()),'equiv',np.exp(np.c_[v[:3],v[:3].sum(1)]).round(2).tolist(),'mixed',mats['base_mix'][n].round(2).tolist(),'rank',mats['base_ranks'][n,2].round(2).tolist())
if __name__=='__main__':
    prepare();run()
