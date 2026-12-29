"""Assess the two-dimensional support and fit a descriptive response surface.
Run check.py followed by draw_map.py. A local archive is optional after the
first verification because the reader can use the anonymous block index.
"""
from pathlib import Path
import hashlib
import json
import tarfile

import numpy as np
from scipy.spatial import cKDTree, Delaunay
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[2] / 'data_summaries'
ROOTS = DATA / '20261204_rules_games/E6a_band_ipw/roots_768_scatter.json'
BRANCH = DATA / '20261125_fix_sync/fix_4080/exp3_decisions_summary.json'
ARCH = OUT.parents[3] / 'server_archives/20261217/4080/records.tar.zst'
SCALE = 140.0  # matches the existing axes
WIDTHS = np.array([.25, .4, .55, .70, .85, 1., 1.2, 1.5, 2.])
NBOOT = 2000

def load(p):
    return json.loads(p.read_text(encoding='utf8'))

def save(p, entries):
    p.write_text(json.dumps(entries, ensure_ascii=False, indent=2)+'\n', encoding='utf8')

def archived_blocks(items):
    """Match all records to the local archive; export no original IDs or hands."""
    dest = OUT/'block_index.json'
    digest=hashlib.sha256(ROOTS.read_bytes()).hexdigest()
    if dest.exists():
        s=load(dest)
        assert s['sha256']==digest
        return np.asarray(s['block'])
    import zstandard
    records={}
    with ARCH.open('rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as rs, \
            tarfile.open(fileobj=rs,mode='r|',bufsize=131072) as archive:
        for m in archive:
            if 'fix_4080/exp3_branches/' in m.name and m.name.endswith('.json'):
                records[m.name]=json.load(archive.extractfile(m))
    rows=[s for member in sorted(records) for s in records[member]]
    assert len(rows)==len(items)==768
    for row,t in zip(rows,items):
        def ranks(action):
            plays=row['outcomes'][str(row['choices'][action])]
            assert len(plays)==8
            return np.array([e['ranks'][row['seat']] for e in plays])
        assert row['band']==t['band'] and row['delta_eff']==t['delta_eff']
        np.testing.assert_allclose(row['risk_diff_range'], [t['r_min'],t['r_max']])
        assert abs(t['r_mid']-(t['r_min']+t['r_max'])/2)<1e-10
        assert t['inclusion']==row['inclusion']
        assert t['push_gain_rank']==np.mean(ranks('fold')-ranks('push'))
        assert t['l1_vs_l0_rank']==np.mean(ranks('L0')-ranks('L1'))
    group=np.unique([s['seed'] for s in rows],return_inverse=True)[1]
    assert len(np.unique(group))==63
    save(dest,dict(sha256=digest,block=group.tolist()))
    return group

def heldout(dist, outcome, block, weights):
    """One entire wall block excluded at a time, with nested bandwidth selection."""
    G=np.eye(block.max()+1)[block]
    gw=G*weights[:,None]
    loss_weights=(gw/gw.sum(0)).T
    pairwise=(block[:,None]!=block[None,:])
    out=[]; all_losses=[]
    # Column j holds the loss by test block i, additionally removing outer block j.
    for width in [np.inf,*WIDTHS]:
        kernel=np.exp(-.5*dist/width**2)*pairwise
        bottom=kernel@gw
        top=kernel@(gw*outcome[:,None])
        den=bottom.sum(1,keepdims=True)
        num=top.sum(1,keepdims=True)
        forecast=num[:,0]/den[:,0]
        out.append(forecast)
        double=(num-top)/np.maximum(den-bottom,1e-100)
        # Use fresh weights where subtracting the dominant block loses precision.
        ii,jj=np.where(den-bottom < 1e-8*den)
        for i,j in zip(ii,jj):
            w0=kernel[i]*weights*(block!=j)
            double[i,j]=np.average(outcome,weights=w0)
        losses=loss_weights@((outcome[:,None]-double)**2)
        np.fill_diagonal(losses,0)
        all_losses.append(losses.sum(0)/(len(losses)-1))
    predictions=np.asarray(out)
    cv=(loss_weights@((predictions-outcome)**2).T).mean(0)
    select=np.argmin(np.asarray(all_losses)[1:],axis=0)
    nested=predictions[1+select[block],np.arange(len(block))]
    base=cv[0]
    inner=(loss_weights@((nested-outcome)**2)).mean()
    return dict(widths=WIDTHS.tolist(), relative_mse_reduction_pct=(100*(1-cv[1:]/base)).tolist(),
                full_data_width=float(WIDTHS[np.argmin(cv[1:])]),
                outer_width_counts=np.bincount(select,minlength=len(WIDTHS)).tolist(),
                null_mse=float(base),nested_mse=float(inner),
                nested_reduction_pct=float(100*(1-inner/base)))

def field(query, z, v, bw, groups, ipw):
    """All fitting is unconstrained: neither the threshold nor band membership enters."""
    ng=groups.max()+1
    boot=np.random.default_rng(20261221).multinomial(ng,np.ones(ng)/ng,size=NBOOT)
    onehot=np.eye(ng)[groups]
    fields=[]
    for start in range(0,len(query),640):
        dist=cdist(query[start:start+640],z,'sqeuclidean')
        kernel=np.exp(-.5*dist/bw**2)
        wn=kernel@onehot
        numer=kernel@(v[:,None]*onehot)
        estimate=numer.sum(1)/wn.sum(1)
        trials=(numer@boot.T)/(wn@boot.T)
        lo,hi=np.quantile(trials,[.025,.975],axis=1)
        # Nearest-seed distance protects against smearing over thinly sampled areas.
        close_blocks=((dist<=1)@onehot>0).sum(1)
        effective=wn.sum(1)**2/(wn**2).sum(1)
        extra=[]
        for w,h in [(ipw,bw),(np.ones_like(ipw),bw*.75),(np.ones_like(ipw),bw*1.25)]:
            k=np.exp(-.5*dist/h**2)
            extra.append((k@(v*w))/(k@w))
        fields.append(np.stack([estimate,lo,hi,close_blocks,effective,*extra]))
    return np.concatenate(fields,axis=1)

def run():
    r=load(ROOTS)
    group=archived_blocks(r)
    x,y,v,u,lower,upper=[np.array([d[key] for d in r]) for key in
                           ['delta_eff','r_mid','push_gain_rank','inclusion','r_min','r_max']]
    w=1/u
    z=np.arcsinh(np.c_[x,y]/SCALE)
    margin=np.arcsinh((x-y)/SCALE)[:,None]
    out={'positions':len(r),'wall_blocks':len(np.unique(group)),'shared_walls_per_pair':8,
         'coordinate':'asinh(points / 140); y = (min risk saving + max risk saving) / 2',
         'note':'Descriptive smoothing of the sampled positions. Positive values favor pushing.'}
    cond=dict(x_zero=(x==0),negative_saving=(y<0),either_side_above_100=(x>100)&(y>100),
              near_origin=(np.abs(x)<100)&(np.abs(y)<100),
              nontrivial_near_line=(x>100)&(y>100)&(np.abs(x-y)<=100),
              critical=(lower<x)&(x<upper))
    out['coverage']={key:[int(m.sum()),int(len(set(group[m])))] for key,m in cond.items()}
    out['near_line_sensitivity']={str(d):int(((x>100)&(y>100)&(np.abs(x-y)<=d)).sum()) for d in [50,100,200,500]}
    # Reproduce the manuscript's block-averaged rank gains using the designated pair.
    source=load(BRANCH)['critical_band_check']
    out['designated_pair']={}
    for b in ['below','inside','above']:
        ix=np.array([d['band']==b for d in r])
        blocks=np.unique(group[ix])
        per_seed=np.array([v[(group==g)&ix].mean() for g in blocks])
        boot=np.random.default_rng(737).integers(len(blocks),size=(1000,len(blocks)))
        ci=np.quantile(per_seed[boot].mean(1),[.025,.975])
        vals=np.r_[per_seed.mean(),ci]
        np.testing.assert_allclose(vals,[s[2]*1.5 for s in [source[b]['mean'],*source[b]['ci95']]],atol=1e-7)
        out['designated_pair'][b]=dict(n=int(ix.sum()),block_count=len(blocks),mean=float(vals[0]),ci95=ci.tolist())
    for nm,coords in [('plane',z),('margin',margin)]:
        dd=cdist(coords,coords,'sqeuclidean')
        out[nm]=heldout(dd,v,group,np.ones_like(v))
        out[nm+'_weighted']=heldout(dd,v,group,w)
    bw=out['plane']['full_data_width']
    print(out['coverage'],out['designated_pair'])
    print([(k,out[k]['full_data_width'],out[k]['nested_reduction_pct']) for k in ['plane','margin','plane_weighted','margin_weighted']],flush=True)
    a=np.linspace(0,np.arcsinh(10000/SCALE),201)
    b=np.linspace(np.arcsinh(-2000/SCALE),np.arcsinh(6500/SCALE),269)
    xx,yy=np.meshgrid(a,b)
    query=np.c_[xx.ravel(),yy.ravel()]
    def support(q):
        inside=Delaunay(z).find_simplex(q)>=0
        near=cKDTree(z).query(q)[0]
        # Radius required to reach fifteen distinct wall blocks.
        d=np.array([cKDTree(z[group==g]).query(q)[0] for g in np.unique(group)])
        r15=np.partition(d,14,axis=0)[14]
        return np.maximum.reduce([np.where(inside,-1.,1.),near/.5-1,r15-1])
    cut=support(query)
    obs=support(z)<=0
    keep=cut<=0
    full=np.full((8,len(query)),np.nan)
    full[:,keep]=field(query[keep],z,v,bw,group,w)
    nz,lo,hi,local,eff,inv,narrow,wide=full[:,keep]
    out['support']=dict(n_observed=int(obs.sum()),definition='Inside data hull, nearest distance <= 0.5 and at least 15 distinct seeds within radius 1.0 in transformed coordinates.',
                        eff_seeds_min=float(eff.min()),mean_range=[float(nz.min()),float(nz.max())],
                        pointwise_below_zero=int((hi<0).sum()),pointwise_above_zero=int((lo>0).sum()),
                        grid_nodes=int(keep.sum()),n_boot=NBOOT)
    save(OUT/'checks.json',out)
    np.savez_compressed(OUT/'surface.npz',a=a,b=b,cut=cut.reshape(xx.shape),
                        fields=full.reshape(8,*xx.shape),bw=bw)
    print(out['support'])
if __name__=='__main__':
    with threadpool_limits(1):
        run()
