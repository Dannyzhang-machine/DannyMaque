"""Rescore the existing recommendations. No new forecasts and no concealed input for any choice."""
from hand_paths import O,D,A,load,sha,np,json
from hand_decisions import best
from pathlib import Path
V=D/'river_audit'
def main():
    verify=load(V/'run_verified.json')
    files=verify['files'];cfg=load(O/'config.json');check=load(O/'sha256.json')
    d=np.load(A/'decisions.npz');idx=~d['fallback']
    assert len(files)==len(cfg['source_ids'])==1030
    chunks=[];den=[];raw=[]
    for g,uid in enumerate(cfg['source_ids']):
        fn='%05d.npz'%uid
        f=V/'raw'/fn;orig=O/'raw'/fn
        assert files[g]['uid']==uid and sha(f)==files[g]['sha256'] and sha(orig)==check[fn]
        with np.load(f) as z,np.load(orig) as data:
            ok=~data['fallback'];n=ok.sum();i=np.arange(n)
            assert (data['id'][ok]==z['id']).all()
            moves=data['choice'][ok,:3].astype(int)
            assert np.array_equal(moves,z['choice'])
            ev=data['ev'][ok].astype('d');win=data['win'][ok]
            risk=data['risk'][ok].astype('d')
            legal=data['legal'][ok];assert np.array_equal(legal,z['legal'])
            val=data['pay'][ok].sum(1).astype('d')
            assert np.array_equal(val,risk[:,3])
            base=np.r_[np.arange(34),4,13,22]
            actual=z['hid'][:,base].astype('d')
            searched=z['searched'][:,base].astype(bool)
            assert np.all(z['nh']==z['n0']-z['held'].sum(1))
            assert np.all(z['nh']>=14-z['indicators'])
            pub=z['pub'][:,base].astype('d')
            assert (pub[~searched]==0).all() and (actual[~searched]==0).all()
            # Pre-existing control of public attack budget from decision_value.py;
            # never recalibrate on concealed states.
            past=np.stack([best(ev-risk[:,l]*ga,legal,win) for l,ga in enumerate([1.,.8784098625183105,.7889037132263184])],1)
            assert all((moves[:,k]==best(ev-risk[:,k],legal,win)).all() for k in range(3))
            # Specific control for the publicly guaranteed no-ron condition.
            safe=data['safe'][ok][:,:,base]
            same=np.stack([best(ev-(data[tag+'_ron'][ok]*data[tag+'_payment'][ok]*(~safe)).sum(1),legal,win) for tag in cfg['order'][:3]],1)
            u=np.stack([moves,past,same],1)
            assert legal[i[:,None,None],u].all()
            public_best=np.where(legal,ev,-np.inf).max(1)
            hidden_best=np.where(legal,actual,-np.inf).max(1)
            pick=lambda arr:arr[i[:,None,None],u]
            stats=np.stack([pick(val),public_best[:,None,None]-pick(ev),hidden_best[:,None,None]-pick(actual),
                            pick(searched),pick(pub),pick(ev),pick(actual),u],axis=3)
            chunks.append(stats)
            den.append(np.stack([hidden_best,(searched&legal).sum(1),legal.sum(1),z['sh'],z['nh'],data['announcement'][ok]],1))
            raw.append(z['id'])
    x=np.concatenate(chunks);info=np.concatenate(den);ids=np.concatenate(raw)
    assert len(x)==idx.sum()==437899 and (ids[:,1]==d['event'][idx]).all() and np.all(ids[:,0]==np.array(cfg['source_ids'])[d['game'][idx]])
    assert np.array_equal(x[:,0,:,7],np.array([d['action'+str(j)][idx] for j in range(3)]).T)
    # Difference accounting for the exact same public choices: avoided liability minus
    # public sacrifice plus the correction due to opponent occupancy.
    np.savez_compressed(V/'paired.npz',id=ids,results=x,flags=info)
    game=d['game'][idx];sel=d['selected'][idx]
    rng=np.random.default_rng(20261223)
    W=np.zeros((3001,1030));W[0]=1
    for s in [True,False]:
        gg=np.unique(game[sel==s])
        W[1:,gg]=rng.multinomial(len(gg),np.ones(len(gg))/len(gg),size=len(W)-1)
    def sums(a):return W@np.bincount(game,weights=a,minlength=1030)
    def ci(z):return [float(z[0]),*np.quantile(z[1:],[.025,.975]).tolist()]
    def report(mode,mask):
        y=x[:,mode]
        n=sums(mask)
        res=dict(n=int(mask.sum()),means=y[mask,:,:4].mean(0).tolist())
        for j,k in [(0,1),(1,2),(0,2)]:
            av=y[:,j,0]-y[:,k,0]
            cost=y[:,k,1]-y[:,j,1]
            costh=y[:,k,2]-y[:,j,2]
            net=av-costh
            ch=y[:,k,7]!=y[:,j,7]
            diff=cost-costh
            assert np.max(np.abs(net-(av-cost+diff)))<1.e-6
            assert (net[~ch]==0).all()
            denom=sums(mask&ch)
            row={key:ci(sums(arr*mask)/n) for key,arr in dict(avoided=av,attack_cost=cost,checked_cost=costh,
                public_net=av-cost,checked_net=net,correction=diff,abs_correction=np.abs(diff),changed=ch,
                only_risk=(costh==0)&ch,exposed_zero=ch&(info[:,0]==0),
                equal_ev=(cost==0)&ch,off_menu=ch&((y[:,j,3]==0)|(y[:,k,3]==0)),
                flip=((av-cost)*net<0)).items()}
            row['per_change']=ci(sums(net*mask)/denom)
            row['mean_abs_correction_per_change']=ci(sums(np.abs(diff)*mask)/denom)
            row['changed_n']=int(denom[0])
            row['checked_avoided_when_no_ev_cost']=ci(sums(av*(costh==0)*mask)/n)
            row['checked_avoided_when_cost_positive']=ci(sums(av*(costh>0)*mask)/n)
            row['positive_correction']=ci(sums(np.maximum(diff,0)*mask)/n)
            row['negative_correction']=ci(sums(np.minimum(diff,0)*mask)/n)
            res[str(j)+str(k)]=row
        return res
    full=np.ones(len(game),bool)
    result=dict(levels=cfg['order'][:3],fields=['potential_bill','public_sacrifice','checked_sacrifice','searched','pub_raw','pub_archived','checked_ev','recommendation'],script=sha(Path(__file__)),paired_sha=sha(V/'paired.npz'),
        games=int(len(np.unique(game))),all=int(len(idx)),n=int(len(game)),no_hazard=int((d['bad'][idx]==0).sum()),
        hidden_all_legal_zero=int((info[:,0]==0).sum()),only_one_searched=int((info[:,1]==1).sum()),pre_reveal=int(info[:,5].sum()),
        main=report(0,full),budget=report(1,full),genbutsu=report(2,full),
        scored_all_three=report(0,(x[:,0,:,3]>0).all(1)),nonzero=report(0,info[:,0]>0))
    assert abs(result['main']['02']['public_net'][0]-9.35887943)<1e-6
    for name in ['main','budget','genbutsu','scored_all_three','nonzero']:
        z=result[name]
        print(name,z['n'],np.round(z['means'],4))
        for k in ['01','12','02']:
            print(k,*(str(t)+' '+str(np.round(z[k][t],3)) for t in ['avoided','checked_cost','correction','checked_net','abs_correction']))
    print({k:v for k,v in result.items() if isinstance(v,int)})
    (V/'review.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
