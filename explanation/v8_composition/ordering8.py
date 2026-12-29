"""Does a scalar ordering help across all subsets of a policy menu?
The four-table, six-candidate main analysis is unchanged. See ordering_plan.md.
"""
from common8 import *
from diagnostics8 import qstat, gap
from oracle8 import oracle

def bottleneck(w):
    # w[i,j] is how much choosing i over j can cost. Compare the minimum
    # over all orders to the largest bottleneck in a simple directed cycle.
    p=len(w)
    assert w.shape==(p,p)
    row,col=np.triu_indices(p,1)
    orders=np.array(list(it.permutations(range(p))))
    costs=np.max(w[orders[:,row],orders[:,col]],1).clip(min=0.)
    index=np.argmin(costs)
    widest=w.copy()
    np.fill_diagonal(widest,0)
    for k in range(p):
        widest=np.maximum(widest,np.minimum(widest[:,k,None],widest[None,k,:]))
    threshold=max(0.,np.diag(widest).max())
    np.testing.assert_allclose(threshold,costs[index],atol=1e-11)
    return dict(loss=threshold,order=orders[index])

def common_scale(a,st=STRATA,alpha=.05):
    n,p,k=a.shape
    diff=a[:,None,:,:]-a[:,:,None,:]
    def criterion(x):
        return bottleneck(x.max(axis=2))
    raw=criterion(diff.mean(0))
    upper=criterion(stats(diff,st,alpha=2*alpha/p)['hi'])
    lower=criterion(stats(diff,st,alpha=2*alpha/(k*p*(p-1)/2))['lo'])
    order=raw['order']
    u=a.mean(0)[order]
    # Verify the monotone approximation with a separate nonincreasing link per table.
    fitted=np.minimum.accumulate(u+raw['loss']/2,axis=0)
    np.testing.assert_allclose(np.max(np.abs(fitted-u)),raw['loss']/2,atol=1e-11)
    assert (np.diff(fitted,axis=0)<=1e-12).all()
    assert lower['loss']-1.e-10<=raw['loss']<=upper['loss']+1.e-10
    optimum_one=np.min(np.max(a.mean(0).max(0)-a.mean(0),axis=1))
    assert optimum_one<=raw['loss']+1e-10
    return dict(tables=k,ranking=order,plugin=raw['loss'],upper=upper['loss'],lower=lower['loss'],
                monotone_sup_estimate=raw['loss']/2,single_winner_plugin=optimum_one)

def all_menus(a,st=STRATA):
    n,p,k=a.shape
    assert p==len(POL)
    bysize={}
    mx=0
    largest=0
    nsets=nsched=0
    # A single ordering by population means is optimal among constant rules for every B.
    means=a.mean((0,2))
    values=a.mean(0)
    for size in range(2,p+1):
        items=[]
        for sub in it.combinations(range(p),size):
            z=oracle(a[:,sub,:],st)
            base=means[list(sub)].max()
            point=values[list(sub)].max(0).mean()-base
            np.testing.assert_allclose(point,z['plugin'],atol=1e-10)
            nsets+=1
            nsched+=z['schedules']
            items.append(dict(group=list(sub),plugin=z['plugin'],upper=z['upper_t']))
        hi=max(entry['upper'] for entry in items)
        b=max(entry['plugin'] for entry in items)
        avg=np.mean([entry['plugin'] for entry in items])
        bysize[str(size)]=dict(n=len(items),subsets=items,upper_for_worst=hi,
                                plug_worst=b,plug_mean=avg)
        mx=max(mx,hi)
        largest=max(largest,b)
    g=gap(a)
    pair=(abs(g.mean(0)).mean()-abs(g.mean((0,2))).mean())/2
    np.testing.assert_allclose(pair,bysize['2']['plug_mean'],atol=1e-10)
    hetero=qstat(g-g.mean(-1,keepdims=True),st)
    assert pair<=hetero['raw_rms']/2+1e-10
    assert nsets==57
    return dict(subsets=nsets,schedules=nsched,order_by_means=np.argsort(-means),
        plugin_max=largest,upper_max=mx,per_size=bysize,pair_value=pair,
        pair_upper_norm=hetero['upper_norm95']/2,pair_heterogeneity=hetero)

def old_ratings():
    data=readjson(REPORT/'old_ratings.json')
    source=REPORT.parent/'20261217-policy-order'/'ratings_input.npz'
    if source.is_file():
        assert digest(source)==data['sha256']
        with np.load(source) as f:
            m=f['strong'].mean(0,dtype=float)
            truth=.5*(m.mean(-1)-m.mean(-2))
            np.testing.assert_allclose([data['values'][k] for k in f['names']],truth,atol=1e-12)
    return data['values']

def evaluate_fixed(a,st=STRATA,alpha=.05):
    old=old_ratings()
    ix=[i for i,n in enumerate(POL) if n in old]
    order=sorted(ix,key=lambda j:-old[POL[j]])
    prs=list(it.combinations(order,2))
    assert len(prs)==10
    x=np.stack([a[:,i]-a[:,j] for i,j in prs],axis=1)
    # Sign here is advantage of selecting the historically higher-rated program.
    r=np.array([old[POL[i]]-old[POL[j]] for i,j in prs])
    assert (r>0).all()
    lo,hi=np.argsort(r).reshape(2,5)
    overall=x.mean(2)
    fixedcost=a[:,order].mean(2)-a[:,order[0]].mean(1,keepdims=True)
    avg=stats(overall.mean(1),st)
    details=stats(overall,st)
    top=stats(overall[:,hi].mean(1),st)
    low=stats(overall[:,lo].mean(1),st)
    delta=stats(overall[:,hi].mean(1)-overall[:,lo].mean(1),st)
    # Single-sided bounds for the true maximum, not simultaneous limits for post hoc contrasts.
    cost=stats(-x,st,alpha=2*alpha)
    safety=stats(fixedcost,st,alpha=2*alpha)
    return dict(order=[POL[i] for i in order],pairs=prs,gap_old=r,adv_by_pair=details,
             overall=avg,large=top,small=low,difference=delta,
             max_loss_observed=max(0.,cost['mean'].max()),max_loss_upper=max(0.,cost['hi'].max()),
             common_observed=safety['mean'].max(),common_upper=safety['hi'].max(),
             mean_prediction_bias=stats((overall-r).mean(1),st))

def contains_furo(d,st=STRATA):
    assert TH==((0,1,2),(0,1,3),(0,2,3),(1,2,3))
    out={}
    for name,(i,j) in TARGETS.items():
        x=d[:,j]-d[:,i]
        out[name]=dict(with_A=stats(x[:,:3].mean(1),st),without_A=stats(x[:,3],st),
                       change=stats(x[:,:3].mean(1)-x[:,3],st,.05/2))
    return out

def compute(main,rep=None):
    x=main
    h=x[:,:,:4]
    d=x[:,:,4:8]
    HD=np.stack([h.mean(2),d.mean(2)],axis=2)
    data=dict(policies=POL,old=old_ratings(),averages=contains_furo(d),
        common_scale={key:common_scale(tab) for key,tab in [('H',h),('D',d),('eight',x)]},
        menus={key:all_menus(tab) for key,tab in [('H',h),('D',d),('HD',HD)]},
        external={key:evaluate_fixed(tab) for key,tab in [('H',h),('D',d)]})
    if rep is not None:
        y=stack_data(x,rep)
        z=(h.mean(2)+2*d.mean(2))/3
        zr=np.stack([z,rep.mean(2)],axis=2)
        data['common_scale']['twenty']=common_scale(y,BLOCK)
        data['menus']['ZR']=all_menus(zr,BLOCK)
    return data

def run(repeat=False):
    rep=measures(*load('repeat'))['rank'] if repeat else None
    result=compute(measures(*load('main'))['rank'],rep)
    control=readjson(REPORT/'main_results.json')['decisions']
    for k,other in [('D','mix'),('H','hom')]:
        ref=control[other]['value']
        cur=result['menus'][k]['per_size']['6']
        np.testing.assert_allclose([cur['plug_worst'],cur['upper_for_worst']],
                                   [ref['plugin'],ref['upper_t']],atol=1e-11)
    if repeat:
        c=readjson(REPORT/'ordering_main.json')
        for loc in ['menus','common_scale','external']:
            for k in c[loc]:
                assert c[loc][k]==json.loads(json.dumps(result[loc][k],default=lambda a:a.tolist()))
    tofile('ordering_all.json' if repeat else 'ordering_main.json',result)
    print('Worst subset and average pair upper',
        {k:(v['upper_max'],v['pair_upper_norm']) for k,v in result['menus'].items()})
    print('Worst pair regret by context',result['common_scale'])

if __name__=='__main__':
    import sys
    run('--repeat' in sys.argv)
