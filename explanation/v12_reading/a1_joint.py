"""Joint A1 analysis. CPU only, frozen human test outputs. No simulation.
Per decision, per opponent, and per legal ID-opponent are separate denominators.
T = ready via engine waits, W = tile completes, R = legal ron, V = hand points.
Empirical H and I condition on exact turn inside each stage. Contributions in
chain() use paired game resampling, as do the within-menu comparisons.
"""
import numpy as np
from a1_decisions import d,boot,averages,pergame,add,LEVELS,G
from a1_information import write
from a1_within import groups,starts
P=d.position
T=d.ten
W=d.wt
R=d.payment>0
V=d.payment
assert not (R&~W).any() and not (W&~T[P]).any()
def cnt(x):return np.add.reduceat(x,starts,axis=0)
nw=cnt(W)
nr=cnt(R)
nc=cnt(d.real>0)
vv=cnt(V)
any_w=(nw>0).any(1)
n_t=T.sum(1)
assert np.array_equal(nc>0,d.anydanger)
assert np.array_equal(nr.sum(1)>0,d.anydanger)
K=d.nlegal.astype('i8')
phase=list(groups())[:4]
def avg(row,mask,vals):
    g=d.game[np.nonzero(mask)[0]]
    row['n']=len(g)
    row['games']=len(np.unique(g))
    est=dict(zip(vals,averages(g,[v[mask] for v in vals.values()])))
    for key,val in est.items():add(row,key,val)
    return est

def entropy(yes,n):
    no=n-yes
    den=np.maximum(1,n)
    return -(yes*np.log2(np.maximum(1,yes)/den)+no*np.log2(np.maximum(1,no)/den))
def chain():
    # Empirical entropy of R per legal ID x opponent, before seeing the table.
    # H(R | T, turn) = P(T) H(R | T=1, turn), since R implies T.
    # H(R | W,T,turn) = H(R | W,turn), since R implies W implies T.
    x=np.stack([K*3,K*n_t,nw.sum(1),nr.sum(1),vv.sum(1),cnt((V>=7700).sum(1))],1)
    by=np.zeros((G,21,6))
    np.add.at(by,(d.game,d.t),x)
    z=boot(by.reshape(G,-1)).reshape(-1,21,6)
    rows=[];each={}
    for ph,sel in groups():
        a=z[:,np.unique(d.t[sel])]
        k,t,w,r,v,big=a.sum(1).T
        h,ht,hw=[entropy(a[:,:,3],a[:,:,i]).sum(1)/k for i in range(3)]
        ds=dict(p_t=t/k,p_w_t=w/t,p_r_w=r/w,p_r=r/k,p_r_t=r/t,mean_v=v/r,p_7700_r=big/r,
                expected_per_id=3*v/k,h_r=h,h_r_after_t=ht,h_r_after_w=hw,
                info_t=(h-ht)/h,info_w_cond_t=(ht-hw)/h,info_legal_after_w=hw/h)
        np.testing.assert_allclose(ds['p_r'],ds['p_t']*ds['p_w_t']*ds['p_r_w'])
        row=dict(period=ph,queries=int(k[0]),ten=int(t[0]),waits=int(w[0]),ron=int(r[0]))
        for name,b in ds.items():add(row,name,b)
        rows.append(row)
        each[ph]=ds
    for a,b in [('late','early'),('middle','early'),('late','middle')]:
        row=dict(period=a+' minus '+b)
        for name in each[a]:add(row,name,each[a][name]-each[b][name])
        rows.append(row)
    write('joint_chain',rows)

def exposure():
    rows=[]
    choices=(d.choice[:,0]!=d.choice[:,2])
    exposure=dict(any_ready=n_t>0,multiple_ready=n_t>=2,any_wait=any_w,
                  any_ron=nc>0,multiple_ron_ids=nc>1,all_ron_ids=nc==K,frac_ron=nc/K,
                  attack_ron=d.loss[:,4]>0,L0_ron=d.loss[:,0]>0,bag_ron=d.loss[:,1]>0,
                  L1_ron=d.loss[:,2]>0,played_ron=d.loss[:,11]>0,
                  L0_to_L1_change=choices,legal_count=K)
    q=d.ev.astype('d')-d.loss
    scores=dict(attack_cost=d.ev[:,0]-d.ev[:,2],avoided=d.loss[:,0]-d.loss[:,2],
                net=q[:,2]-q[:,0],base_gap=q[:,3]-q[:,0],remaining_gap=q[:,3]-q[:,2])
    for ph,m in groups():
        filters=[('all',m),('points',m&~d.fb)]
        if not ph.startswith('t'):
            filters+=[('1_ready',m&(n_t==1)),('2plus_ready',m&(n_t>1)),
                      ('any_ready',m&(n_t>0)),('riichi',m&d.ri.any(1)),('quiet',m&~d.ri.any(1)),
                      ('fallback',m&d.fb),('selected',m&d.selected[d.game]),('other',m&~d.selected[d.game])]
            for ss,a in [('ready',d.sh==0),('one_away',d.sh==1),('two_plus',d.sh>1)]:
                filters.extend([('self_'+ss,m&a),('points_'+ss,m&a&~d.fb)])
        for key,mask in filters:
            row=dict(period=ph,subset=key)
            avg(row,mask,dict(exposure,**scores) if key.startswith('points') else exposure)
            rows.append(row)
    write('joint_exposure',rows)

def types():
    rows=[]
    prob=np.clip(d.tp.astype('d'),1.e-7,1-1.e-7)
    ce=-np.log2(np.where(T[:,:,None],prob,1-prob))
    cols=[('riichi',d.ri),('closed_undeclared',~d.ri&(d.op==0)),
          ('one_call',d.op==1),('more_calls',d.op>=2)]
    assert np.all(sum(m.astype(int) for _,m in cols)==1)
    for ph,m in phase:
        for name,mask in cols:
            s=mask&m[:,None]
            g=d.game[np.nonzero(s)[0]]
            row=dict(period=ph,opponent=name,n=len(g),games=len(np.unique(g)))
            sub=[T[s],nw[s],nr[s],vv[s],(T*K[:,None])[s],*ce[s].T]
            n,t,w,r,v,tk,l0,lb,l1,totalt,totalr=boot(np.stack(
                [pergame(g)]+[pergame(g,u) for u in sub]+[pergame(d.game[m],n_t[m]),
                pergame(d.game[m],nr[m].sum(1))],1)).T
            for k,q in dict(p_t=t/n,share_t=t/totalt,share_r=r/totalr,p_w_t=w/tk,p_r_w=r/w,
                            mean_v=v/r,ce0=l0/n,ceb=lb/n,ce1=l1/n,
                            bag=(l0-lb)/n,seq=(lb-l1)/n).items():add(row,k,q)
            rows.append(row)
    write('joint_opponents',rows)

def paired(y,p,skip_known):
    # One positive and one negative tile ID drawn uniformly from the same hand
    # for the same opponent. Tie score 0.5. Weight eligible menus equally.
    valid=~d.safe if skip_known else np.ones_like(y,dtype=bool)
    hits=y & valid
    misses=~y & valid
    i,j=np.nonzero(hits)
    dec=P[i]
    ok=cnt(misses)[dec,j]>0
    i,j,dec=i[ok],j[ok],dec[ok]
    take=starts[dec,None]+np.arange(K.max())
    used=take<starts[dec,None]+K[dec,None]
    take=np.minimum(take,len(P)-1)
    used&=misses[take,j[:,None]]
    assert used.any(1).all()
    table=np.zeros((*T.shape,3))
    for k in range(3):
        pos=p[i,j,k,None]
        neg=p[take,j[:,None],k]
        z=((pos>neg)+.5*(pos==neg))
        win=(z*used).sum(1)/used.sum(1)
        np.add.at(table[:,:,k],(dec,j),win)
    denom=cnt(hits)
    sel=(denom>0)&(cnt(misses)>0)
    assert np.all(T[sel])
    return sel,table/np.maximum(1,denom[:,:,None])
def discrimination():
    rows=[];saved={}
    for key,y,p in [('wait',W,d.wp),('ron',R,d.rp)]:
        for skip in (False,True):
            incl,s=paired(y,p,skip)
            for ph,m in phase:
                for name,ss in [('all',incl),('riichi',incl&d.ri),('undeclared',incl&~d.ri)]:
                    ok=m[:,None]&ss
                    row=dict(period=ph,target=key,skip_known=skip,opponent=name)
                    a=avg(row,ok,{k:s[:,:,l] for l,k in enumerate(LEVELS)})
                    l,b,f=a.values()
                    stats=dict(a,bag=b-l,seq=f-b,total=f-l)
                    for k,v in stats.items():add(row,k,v)
                    rows.append(row)
                    saved[ph,name]=stats
            for name in ('all','riichi','undeclared'):
                row=dict(period='late minus early',target=key,skip_known=skip,opponent=name)
                for k,v in saved['late',name].items():add(row,k,v-saved['early',name][k])
                rows.append(row)
    write('joint_pairs',rows)
def survivor_check():
    """Sensitivity only. Match on game, hand-start event and acting seat.
    Use the first eligible observation at the chosen draw count after calls.
    This sample conditions on future survival and is not a prospective test.
    """
    from a1_reduce import D,A,load
    ids=load(A/'verified.json')['games']
    parts=[]
    for u in ids:
        with np.load(D/'raw'/('%05d.npz'%u)) as f:parts.append(f['id'])
    raw=np.concatenate(parts)
    assert np.all(raw[:,1]==d.event) and np.all(raw[:,2]==d.seat)
    assert np.all(raw[:,0]==np.array(ids)[d.game]) and np.all(raw[:,7]==d.t)
    _,h=np.unique(raw[:,[0,3,2]],axis=0,return_inverse=True)
    flags=[('draws_4_9_14',(4,9,14)),('draws_5_10_15',(5,10,15))]
    rows=[]
    for label,ts in flags:
        ids_at=[]
        for t in ts:
            idx=np.flatnonzero(d.t==t)
            select=np.full(h.max()+1,len(h),int)
            np.minimum.at(select,h[idx],idx)
            ids_at.append(select)
        z=np.stack(ids_at,1)
        z=z[(z<len(h)).all(1)]
        assert np.all(d.game[z]==d.game[z[:,0],None])
        g=d.game[z[:,0]]
        saved=[]
        for t,ix in zip(ts,z.T):
            row=dict(cohort=label,turn=t,n=len(g),games=len(np.unique(g)))
            u=boot(np.stack([pergame(g,a[ix]) for a in [n_t>0,n_t>1,any_w,nc>0,nc>1,K*3,n_t*K,
                nw.sum(1),nr.sum(1),vv.sum(1),d.loss[:,0]>0,d.loss[:,2]>0,np.ones(len(h))]],1))
            t0,tm,wa,ra,rm,k,tk,w,r,v,da,db,n=u.T
            stats=dict(any_ready=t0/n,multiple_ready=tm/n,any_wait=wa/n,any_ron=ra/n,multiple_ron_ids=rm/n,
                p_t=tk/k,p_w_t=w/tk,p_r_w=r/w,p_r=r/k,mean_v=v/r,info_t=1-entropy(r,tk)/entropy(r,k),
                L0_ron=da/n,L1_ron=db/n)
            for key,b in stats.items():add(row,key,b)
            rows.append(row)
            saved.append(stats)
        row=dict(cohort=label,turn='last minus first',n=len(g),games=len(np.unique(g)))
        for key,b in saved[-1].items():add(row,key,b-saved[0][key])
        rows.append(row)
    write('joint_matched',rows)
if __name__=='__main__':
    print('t >=1',sum(d.t>0),'riichi no waits',np.sum(d.ri&~T),flush=True)
    for method in [chain,exposure,types,discrimination,survivor_check]:
        method()
        print(method.__name__,flush=True)
