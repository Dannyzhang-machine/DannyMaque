"""How well can *any* total order work? A bottleneck-cycle diagnostic on observed contrasts.
All subsets and graphs refer to the observed, potentially incomplete, comparison grid.
"""
from diagnostics import read,matched,here,combinations,json,np
from graphlib import TopologicalSorter, CycleError

def bottleneck(weights):
    # edge i -> j if choosing j over i can cost more than delta.
    # A topological order exists exactly when those requirements are consistent.
    levels=np.unique(np.maximum(0,weights))
    def test(delta):
        ordering=TopologicalSorter()
        for i,j in zip(*np.where(weights>delta)):
            ordering.add(int(j),int(i))
        return list(ordering.static_order())
    lo,hi=-1,len(levels)-1
    while hi-lo>1:
        mid=(hi+lo)//2
        try:
            test(levels[mid])
            hi=mid
        except CycleError:
            lo=mid
    witness=[]
    if hi:
        try: test(levels[hi-1])
        except CycleError as e: witness=e.args[1]
    return float(levels[hi]),witness

def order_check(cols,samples,names,seed=261217):
    # All substitutions use a common wall index. Opposing trio identities are
    # labels only. Both directions for every contrast are included in the graph.
    n=len(samples)
    mu=samples.mean(0)
    se=samples.std(0,ddof=1)/np.sqrt(n)
    assert np.all(se>0)
    obs=np.zeros((10,10))
    low=obs.copy()
    high=obs.copy()
    z=[]
    rng=np.random.default_rng(seed)
    for _ in range(40):
        w=rng.multinomial(n,np.full(n,1/n),size=250)/n
        z.extend(np.max(np.abs((w@samples-mu)/se),axis=1))
    c=np.quantile(z,.95)
    for k,(i,j,tri) in enumerate(cols):
        for src,dst,sgn in [(i,j,1),(j,i,-1)]:
            obs[src,dst]=max(obs[src,dst],sgn*mu[k])
            low[src,dst]=max(low[src,dst],sgn*mu[k]-c*se[k])
            high[src,dst]=max(high[src,dst],sgn*mu[k]+c*se[k])
    raw,witness=bottleneck(obs)
    require,wlow=bottleneck(low)
    upper,_=bottleneck(high)
    return dict(contrasts=len(cols),wall_ids=n,absolute_max_t95=c,raw_minimax_loss=raw,
                estimated_simultaneous_range=[require,upper],
                empirical_cycle=[names[i] for i in witness],
                lower_limit_cycle=[names[i] for i in wlow],
                num_edges_above_zero=int(np.sum(low>0)))
def run():
    names,K,ranks,V,full=read()
    y=(1.5-ranks.mean(2)).reshape(600,-1)
    rows=matched(K,y)
    mix=[(i,j,t,x) for (i,j),sets in rows.items() for t,x in sets]
    hom=[(i,j,k,V[:,i,k]-V[:,j,k]) for i,j in combinations(range(10),2) for k in range(10) if k not in (i,j)]
    out={}
    for name,grid in [('matched_mixed',mix),('homogeneous',hom)]:
        out[name]=order_check([v[:3] for v in grid],np.stack([v[3] for v in grid],axis=1),names)
    (here/'order_bounds.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(out)
if __name__=='__main__':run()
