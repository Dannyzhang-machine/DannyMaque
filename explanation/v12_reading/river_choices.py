"""A1 retrospective diagnostic on the existing recommendations. No training.
Weak maximizers are allowed (even tied pure attack at gamma=0).
"""
from hand_paths import O,D,A,load,sha,np,json
from hand_decisions import best
from pathlib import Path
P=D/'river_audit';T=P/'choice_set';T.mkdir(exist_ok=True)
def supported(e,r,leg):
    # support all a such that (e[a]-e[b]) >= g*(r[a]-r[b]) for all b
    # also allow the pure minimum risk endpoint by itself as a liberal convention, tracked separately
    lo=np.zeros_like(e);hi=np.full_like(e,np.inf);dom=np.zeros_like(leg);bad=np.zeros_like(leg)
    for j in range(e.shape[1]):
        de=e-e[:,j,None];dr=r-r[:,j,None];mask=leg[:,j,None]&leg
        ratio=de/np.where(dr==0,1,dr)
        lo=np.maximum(lo,np.where(mask&(dr<0),ratio,0))
        hi=np.minimum(hi,np.where(mask&(dr>0),ratio,np.inf))
        bad |=mask&(dr==0)&(de<0)
        dom |=mask&(de<0)&(dr>0)
    ok=leg&(~bad)&(lo<=hi)
    any_min=leg&(r==np.where(leg,r,np.inf).min(1,keepdims=True))
    assert not (dom&ok).any()
    return ok|any_min,dom,ok
def one():
    conf=load(O/'config.json'); checks=load(O/'sha256.json');orig=load(P/'run_verified.json')
    result={}
    for g,u in enumerate(conf['source_ids']):
        name='%05d.npz'%u
        assert sha(O/'raw'/name)==checks[name] and sha(P/'raw'/name)==orig['files'][g]['sha256']
        with np.load(O/'raw'/name) as z, np.load(P/'raw'/name) as held:
            m=~z['fallback'];n=m.sum();i=np.arange(n)
            assert np.array_equal(z['id'][m],held['id'])
            legal=z['legal'][m];ev=z['ev'][m].astype('d');win=z['win'][m]
            order=np.argsort(~legal,axis=1,kind='stable')[:,:legal.sum(1).max()]
            pick=lambda a:a[i[:,None],order]
            e=pick(ev);leg=pick(legal);w=pick(win)
            base=np.r_[np.arange(34),4,13,22]
            L=pick(z['pay'][m].sum(1).astype('d'))
            ae=pick(held['hid'][:,base].astype('d'))
            se=pick(held['searched'][:,base].astype(bool))
            safe=z['safe'][m][:,:,base]
            rr=[pick(z['risk'][m,k]).astype('d') for k in range(3)]
            common=[pick((z[t+'_ron'][m]*z[t+'_payment'][m]*(~safe)).sum(1)).astype('d') for t in conf['order'][:3]]
            def add(key,x):result.setdefault(key,[]).append(x)
            add('game',np.full(n,g));add('event',held['id'][:,1])
            add('unique',(leg&(e==np.where(leg,e,-np.inf).max(1,keepdims=True))).sum(1)==1)
            add('riichi',z['riichi'][m].any(1))
            for tag,r in [('main',rr),('safe',common)]:
                a=[best(e-v,leg,w) for v in r]
                if tag=='main':assert np.array_equal(np.stack([order[i,x] for x in a],1),held['choice'])
                for j in [0,1]:
                    S,dom,finite=supported(e,r[j],leg)
                    assert S[i,a[j]].all()
                    for k in range(j+1,3):
                        b=a[j];c=a[k];q=e-r[k]
                        restricted=best(q,S,w)
                        assert np.all((restricted==c)==S[i,c])
                        assert np.all((e-r[j])[i,b]>=(e-r[j])[i,c])
                        assert np.all(q[i,c]>=q[i,restricted])
                        # Does even a policy taking the richer scores but restricted to the old
                        # choice set lose? Check actual pay and both valuations of offense.
                        U=ae-L;U0=e-L
                        delta=lambda x:x[i,c]-x[i,b]
                        extra=lambda x:x[i,c]-x[i,restricted]
                        vals=dict(ch=b!=c,un=~S[i,c],dom=dom[i,c],unfinite=~finite[i,c],
                            lost=delta(U),via=U[i,restricted]-U[i,b],extra=extra(U),
                            bill=-delta(L),sacrifice=-delta(ae),bill_extra=-extra(L),cost_extra=-extra(ae),
                            public=delta(U0),extra_public=extra(U0),searched=se[i,b]&se[i,c]&se[i,restricted],
                            strict_old=(delta(e)<0)&(delta(r[j])>0),less=delta(e)<0,more=delta(e)>0,
                            count=S.sum(1),legal=leg.sum(1),newron=(L[i,c]>0).astype(int)-(L[i,b]>0))
                        for suffix,v in vals.items():add(tag+str(j)+str(k)+'_'+suffix,v)
    np.savez_compressed(T/'raw.npz',**{k:np.concatenate(v) for k,v in result.items()})
def report():
    z=dict(np.load(T/'raw.npz'));d=np.load(A/'decisions.npz');m=~d['fallback']
    g=z['game'];sel=d['selected'][m]
    assert np.array_equal(g,d['game'][m]) and np.array_equal(z['event'],d['event'][m])
    assert len(g)==437899
    rng=np.random.default_rng(20261230);W=np.zeros((2501,1030));W[0]=1
    for b in (False,True):
        h=np.unique(g[sel==b]);W[1:,h]=rng.multinomial(len(h),np.full(len(h),1/len(h)),size=2500)
    def sums(x):return W@np.bincount(g,weights=x,minlength=1030)
    def ci(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
    out={}
    for key in ['main01','main12','main02','safe01','safe12','safe02']:
        v={k.split('_',1)[1]:a for k,a in z.items() if k.startswith(key+'_')}
        assert np.allclose(v['lost'],v['extra']+v['via'])
        assert np.all(v['un']<=v['ch']) and np.all(v['extra'][~v['un']]==0)
        def run(mask):
            a=lambda x:sums(x*mask)
            n=sums(mask);C=a(v['ch']);U=a(v['un']);Z=a(v['lost']);q=v['un']
            obj=dict(n=int(n[0]),changed=int(C[0]),outside=int(U[0]),freq=ci(U/C),share=ci(a(v['lost']*q)/Z),
                extra_share=ci(a(v['extra'])/Z),dom=ci(a(v['dom'])/C),strict_old=ci(a(v['strict_old'])/C),
                outside_net=ci(a(v['lost']*q)/n),inside_net=ci(a(v['lost']*~q)/n),finite=ci(a(v['unfinite'])/C))
            for k in ('lost','via','extra','bill','sacrifice','bill_extra','cost_extra','public','extra_public','count','legal','newron'):
                obj[k]=ci(a(v[k])/n)
            return obj
        res=run(np.ones(len(g),bool))
        print(key,res['changed'],res['outside'],'freq',res['freq'],'dom',res['dom'][0],'net',res['lost'],'restricted',res['via'],'extra',res['extra'],'extra_share',res['extra_share'],flush=True)
        out[key]=dict(all=res,unique=run(z['unique']),searched=run(v['searched']),background=run(~sel),selected=run(sel))
    out['script']=sha(Path(__file__));out['raw']=sha(T/'raw.npz')
    (T/'results.json').write_text(json.dumps(out,indent=1,allow_nan=False))
if __name__=='__main__':one();report()
