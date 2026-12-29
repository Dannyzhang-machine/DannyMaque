"""Identify the precise comparison the old data do and do not permit.
Recompute both old batches including the supplementary 400 homogeneous walls.
No new simulator output is used to choose the historical lineups.
"""
from common8 import REPORT,readjson,digest,tofile,stats
import numpy as np
from scipy.optimize import linprog
from collections import defaultdict,Counter
from pathlib import Path
VERSION=('it240','rl_v1')

def historical():
    earlier=REPORT.parent/'20261214-transfer'
    source=REPORT.parent/'20261217-policy-order'
    with np.load(source/'lineups.npz',allow_pickle=False) as z:
        all_tables=z['lineups'].tolist()
        mix=1.5-z['ranks'].astype(float).mean(2)
    assert mix.shape==(67,600,4)
    with np.load(source/'ratings_input.npz',allow_pickle=False) as z:
        names=z['names'].tolist()
        initial=z['strong'].astype(float)
    with np.load(earlier/'node25.npz',allow_pickle=False) as z:
        tags=z['tags'].tolist()
        rk=z['ranks']
        score=z['scores']
        np.testing.assert_array_equal(rk,np.argsort(np.argsort(-score,axis=-1,kind='stable'),axis=-1))
    def h(p,x):
        prefix=initial[:,names.index(p),names.index(x)]
        parts=[tags.index(f'hom/{p}__{x}/{i:04}') for i in range(200,600,25)]
        extra=1.5-np.diagonal(rk[parts],axis1=-2,axis2=-1).mean(-1).ravel()
        return np.r_[prefix,extra]
    opp=[u for u in names if u not in VERSION]
    H=np.stack([h(VERSION[0],u)-h(VERSION[1],u) for u in opp],1)
    assert H.shape==(600,8)
    def collect(n):
        d=defaultdict(lambda:defaultdict(list))
        for k,line in enumerate(all_tables[:n]):
            for j,p in enumerate(line):
                d[tuple(line[j+1:]+line[:j])][p].append(mix[k,:,j])
        return d
    def inventory(d):
        return dict(contexts=len(d),table_max=max(len(v) for v in d.values()),
            with_both_learners=sum(all(p in v for p in VERSION) for v in d.values()),
            counts_by_candidates=dict(Counter(len(w) for w in d.values())),
            two_plus_one=sum(1 for q in d if len(set(q))==2))
    basic=collect(48)
    total=collect(67)
    by_line=defaultdict(list)
    for t,cell in total.items():
        if not all(k in cell for k in VERSION):continue
        assert all(len(cell[k])==1 for k in VERSION)
        delta=cell[VERSION[0]][0]-cell[VERSION[1]][0]
        by_line[tuple(sorted(t))].append((t,delta))
    trios=sorted(by_line)
    orig=[sorted(v[0] for v in by_line[tr]) for tr in trios]
    assert len(trios)==18 and sum(map(len,orig))==19
    assert all(len(set(t))==3 and set(t)<=set(opp) for t in trios)
    raw=np.stack([np.mean([v[1] for v in by_line[t]],0) for t in trios],axis=1)
    freqs=Counter(k for t in trios for k in t)
    weights=np.array([freqs[v] for v in opp])/54
    origs=[q for rows in orig for q in rows]
    seats=np.array([[[int(k==v) for v in opp] for k in o] for o in origs])
    # Can ANY nonnegative weighting of the 19 observed orders have the same
    # type distribution at every relative seat? Check the LP and a separating witness.
    A=np.column_stack([seats[:,0]-seats[:,1],seats[:,0]-seats[:,2]])
    b=linprog(np.zeros(len(A)),A_eq=np.vstack([A.T,np.ones(len(A))]),b_eq=np.r_[np.zeros(16),1.],
              bounds=(0,None),method='highs')
    cert=linprog(np.zeros(A.shape[1]),A_ub=-A,b_ub=-np.ones(len(A)),bounds=(None,None),method='highs')
    assert b.status==2 and cert.success
    w=np.rint(cert.x*1e4).astype(int)
    assert np.all(A@w>0)
    weights_by_seat=np.mean([np.mean([seats[origs.index(t)] for t in order],axis=0) for order in orig],axis=0)
    np.testing.assert_allclose(weights_by_seat.mean(0),weights)
    d=raw.mean(1)
    hfull=H@weights
    results={}
    for label,idx in [('first200',slice(0,200)),('next400',slice(200,None)),('all600',slice(None))]:
        comp=np.stack([d,H.mean(1),hfull,d-hfull],axis=1)[idx]
        results[label]=stats(comp,np.zeros(len(comp),int))
    np.testing.assert_allclose(results['all600']['mean'],[.02091435185185185,.010052083333333333,
                                        .0097608024691358,.011153549382716049],atol=1e-12)
    obs=readjson(earlier/'results.json')
    # Verify the exact reported means, not just the displayed rounded values.
    def scalars(t):
        if isinstance(t,dict):
            for v in t.values():yield from scalars(v)
        elif isinstance(t,list):
            for v in t:yield from scalars(v)
        elif isinstance(t,float):yield t
    for x in results['all600']['mean']:assert any(abs(x-z)<1e-12 for z in scalars(obs))
    design=dict(learners=VERSION,opponents=opp,trios=trios,orders=orig,exposures=[freqs[t] for t in opp])
    audit=dict(panels={'48':inventory(basic),'67':inventory(total)},weights_by_seat=weights_by_seat,
         infeasible=not b.success,integer_certificate=w,minimum_positive=int((A@w).min()),
         labels=['mixed','hom_equal','hom_matched','mixed_minus_matched'],periods=results,
         complete_wall_support=[600,600],trios=trios,differences=raw.mean(0),
         sources={f.name:digest(f) for f in [source/'ratings_input.npz',source/'lineups.npz',earlier/'node25.npz',
              earlier/'results.json']})
    return design,audit
if __name__=='__main__':
    design,audit=historical()
    tofile('bridge_rosters.json',design)
    tofile('historical_audit.json',audit)
    print('Old audit, fully matched',audit['periods']['all600'])
    print('observed ordered panels',audit['panels'])
