"""Predefined paired comparisons. Run on the portable summaries with Python + NumPy."""
from collections import defaultdict, Counter
import json
from pathlib import Path
import numpy as np
import jobs
from jobs import A,B,F,P,Q,others,common,lines
from scoring import REPORT, SEED

DRAWS=10000
def estimate(point,bs):
    lo,hi=np.quantile(bs,[.025,.975])
    return dict(mean=float(point),ci95=[float(lo),float(hi)])

def weights(n,seed=SEED):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=DRAWS)/n

def batch(m):
    # All columns refer to exactly the same wall IDs.
    w=weights(len(next(iter(m.values()))))
    y=np.column_stack(list(m.values()))
    out=w@y
    return {name:estimate(y[:,k].mean(),out[:,k]) for k,name in enumerate(m)}

def prior_results(z):
    y=z['tournament_gains']
    direct=z['tournament_direct']
    s=y.mean(0)[:,0]
    t=.6*direct+.4*s
    np.testing.assert_allclose([s.mean(),t.mean()],[.02828125,.0316875])
    g=batch(dict(substitution=s,score=y.mean(0)[:,1],direct=direct,overall=t,adjusted_direct_minus_sub=.75*direct-s))
    g['trio_gains']={','.join(k):float(a[:,0].mean()) for k,a in zip(z['tournament_trios'],y)}
    return g

def read_parts(files,partial=False):
    blocks={}
    host={}
    dev={}
    for file in files:
        with np.load(file,allow_pickle=False) as z:
            tags,ranks,scores=z['tags'],z['ranks'],z['scores']
            assert ranks.shape==scores.shape==(len(tags),25,4,4)
            assert (np.sort(ranks,axis=3)==np.arange(4)).all()
            assert (scores.sum(axis=3)==100000).all()
            assert (np.diff(np.take_along_axis(scores,ranks.argsort(axis=3),axis=3),axis=3)<=0).all()
            for tag,r,s,device in zip(tags,ranks,scores,z['devices']):
                assert tag not in blocks,tag
                blocks[str(tag)]=r,s
                host[str(tag)]=file.stem
                dev[str(tag)]=str(device)
    rows=jobs.plan()
    assert set(blocks)<={tag for tag,*_ in rows}
    if not partial:assert len(blocks)==len(rows),(len(blocks),len(rows))
    data=defaultdict(list)
    for tag,names,seed,key in rows:
        if tag not in blocks: continue
        main=next(n for n in names if names.count(n)==1) if tag.startswith('target/') else next(n for n in names if n in (A,B))
        index=names.index(main)
        ix=(np.arange(4)+index)%4
        y=np.stack([r[:,np.arange(4),ix] for r in blocks[tag]],axis=-1)
        cell=tag.rsplit('/',1)[0]
        data[cell].append((int(tag[-4:]),y,host[tag]))
    out={}
    for k,values in data.items():
        idx,samples,hosts=zip(*values)
        out[k]=(np.concatenate(samples),np.repeat(hosts,25),np.array(idx))
        if not partial:
            start=200 if k.startswith('hom/') else 0
            np.testing.assert_array_equal(idx,np.arange(len(idx))*25+start)
    return out

def diff(after,before):
    assert after.shape==before.shape
    return (before[...,0]-after[...,0]).mean(1)

def transfer(z,results):
    hom={}
    for n in common:
        def both(f):
            return np.concatenate([z[f'{f}__{n}'],results[f'hom/{f}__{n}'][0]])
        hom[n]=diff(both(A),both(B))
    # Average the two opposite cyclic orders for the repeated set of opponents.
    grouped=defaultdict(list)
    order_values={}
    for i,t in enumerate(lines):
        if len(set(t)&{A,B})!=1: continue
        key=f'L{i:02d}'
        old=z[key]
        new=results[f'mixed/{key}'][0]
        g=diff(old,new) if A in t else diff(new,old)
        grouped[tuple(sorted(set(t)-{A,B}))].append(g)
        order_values[str(i+1)]=g
    assert len(order_values)==19 and len(grouped)==18
    m=np.array([np.mean(g,axis=0) for g in grouped.values()])
    ref=np.array([np.mean([hom[n] for n in trio],axis=0) for trio in grouped])
    assert ref.shape==m.shape==(18,600)
    v=dict(mixed=m.mean(0),same_mix_weights=ref.mean(0),delta=(m-ref).mean(0),
           hom8=np.mean(list(hom.values()),axis=0),all19=np.mean(list(order_values.values()),axis=0))
    np.testing.assert_allclose(v['hom8'][:200].mean(),-.00828125)
    # Secondary comparison on earlier lineups where both models played together.
    shared_lead=z['original_shared_leads'].mean(0)
    v.update(shared_lead=shared_lead,scaled_shared=.75*shared_lead,
             mixed_less_scaled_shared=m.mean(0)-.75*shared_lead)
    intervals={k:batch({name:a[sl] for name,a in v.items()}) for k,sl in
               [('pooled',slice(None)),('old200',slice(200)),('later400',slice(200,None))]}
    # Estimate typical heterogeneity from paired, centered gains. Subtract the sample
    # variance of each wall-level contrast divided by n. No inference on a supremum.
    def rms(g,center=False):
        y=g-g.mean(0) if center else g
        values=(y.mean(1)**2).mean()
        noise=y.var(1,ddof=1).mean()/y.shape[1]
        return dict(raw=float(np.sqrt(values)),noise=float(np.sqrt(noise)),corrected=float(np.sqrt(max(0.,values-noise))))
    # A held-out choice between two trained policies. No choice uses later walls.
    per=m[:,:200].mean(1)>=0
    shared=m[:,:200].mean()>=0
    net=((per.astype(int)-int(shared))[:,None]*m[:,200:]).mean(0)
    return dict(intervals=intervals,homogeneous={k:float(a.mean()) for k,a in hom.items()},
        by_order={k:float(a.mean()) for k,a in order_values.items()},
        by_trio={','.join(k):dict(mixed=float(g.mean()),weighted_hom=float(h.mean()),delta=float((g-h).mean()))
            for k,g,h in zip(grouped,m,ref)},
        n_positive_mixed=int((m.mean(1)>0).sum()),n_positive_hom=int(sum(a.mean()>0 for a in hom.values())),
        rms_centered_mixed_gains=rms(m,center=True),rms_mixed_minus_hom=rms(m-ref),
        exploratory_policy_selection=dict(shared=A if shared else B,n_separate_A=int(per.sum()),
            difference=batch({'separate_minus_shared':net})['separate_minus_shared']))

def target(results):
    # Disjoint trios. Re-sample within each host x trio stratum. A histogram of
    # quarter-rank differences gives exactly the wall bootstrap without large arrays.
    rng=np.random.default_rng(SEED+1)
    raw,boot=[],[]
    seen=Counter()
    by_host=defaultdict(dict)
    cells={}
    for opponent in [F,*others]:
        a,hosts,idx=results[f'target/{Q}__{opponent}']
        b,bhosts,bidx=results[f'target/{P}__{opponent}']
        np.testing.assert_array_equal(hosts,bhosts)
        np.testing.assert_array_equal(idx,bidx)
        g=diff(a,b)
        assert len(g)==(6400 if opponent==F else 800)
        sample=np.zeros(DRAWS)
        for host in sorted(set(hosts)):
            values,counts=np.unique(g[hosts==host],return_counts=True)
            k=int(counts.sum())
            hist=rng.multinomial(k,counts/k,size=DRAWS)@values
            sample+=hist
            by_host[host][opponent]=(g[hosts==host].mean(),hist/k,k)
            seen[host]+=k
        sample/=len(g)
        raw.append(g.mean())
        boot.append(sample)
        cells[opponent]=dict(**estimate(g.mean(),sample),n=len(g),before=1+float(b[...,0].mean()),after=1+float(a[...,0].mean()))
    ref=np.mean(raw[1:])
    ref_bs=np.mean(boot[1:],axis=0)
    stratified={}
    for device,rows in by_host.items():
        tar,samples,k=rows[F]
        assert all(rows[n][2]*8==k for n in others)
        elsewhere=np.mean([rows[n][0] for n in others])
        control=np.mean([rows[n][1] for n in others],axis=0)
        stratified[device]=dict(target=estimate(tar,samples),others=estimate(elsewhere,control),
                                 extra=estimate(tar-elsewhere,samples-control),target_walls=k)
    return dict(target=cells[F],other_mean=estimate(ref,ref_bs),extra=estimate(raw[0]-ref,boot[0]-ref_bs),by_device=stratified,
        cells=cells,by_host_walls=dict(seen),n_positive_other=int(np.sum(np.array(raw[1:])>0)))

def main(folder=REPORT):
    with np.load(folder/'prior.npz',allow_pickle=False) as z:
        data=read_parts([folder/'node70.npz',folder/'node25.npz'])
        findings=dict(tournament=prior_results(z),transfer=transfer(z,data),target=target(data))
    (folder/'results.json').write_text(json.dumps(findings,indent=2,allow_nan=False)+'\n')
    print('mixed/mono',findings['transfer']['intervals']['pooled'])
    print('target',findings['target']['target'],findings['target']['other_mean'],findings['target']['extra'])

if __name__=='__main__': main()
