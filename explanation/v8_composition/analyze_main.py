"""Analysis locked separately from score generation; run with the two complete main archives."""
import numpy as np
from common8 import *
from oracle8 import oracle,heldout,binary
from diagnostics8 import (Hproj,gap,qstat,pairs_and_design,compare_models,composition_safety,
                          marginal_law_sensitivity,order_defect,resample_check)
import csv

def breakdown(r):
    # Each contribution counts whether the focal player beats that particular rival.
    # Opponent exposures are aligned by type AND relative position on the same wall.
    wins=(r[...,0,None]<r[...,1:]).mean(-2)
    np.testing.assert_allclose((wins-.5).sum(-1),1.5-r[...,0].mean(-1))
    output={}
    typ=GRID1[BLOCK,4:]
    for name,(i,j) in TARGETS.items():
        d=wins[:,j]-wins[:,i]
        mix=d[:,4:]
        # Slots stay fixed: replace all opponents by copies of the type at that slot.
        ref=np.stack([d[np.arange(len(r))[:,None],typ[:,:,k],k] for k in range(3)],2)
        # Reindex to ascending type INSIDE EACH TRIO, independently of its seating order.
        order=np.argsort(typ,axis=2)
        actual=np.take_along_axis(mix,order,axis=2)
        same_position=np.take_along_axis(ref,order,axis=2)
        # For the exact per-wall identity average all three same-type rivals.
        # The alternative estimator below matches one particular relative seat;
        # they agree in expectation over balanced seats, not in a finite sample.
        baseline=d[:,:4].mean(-1)[:,np.array(TH)]
        residual=actual-baseline
        np.testing.assert_allclose(residual.sum(-1),
            mix.sum(-1)-Hproj(d[:,:4].sum(-1)),atol=1.e-10)
        shift=residual.sum(2,keepdims=True)
        shared=np.broadcast_to(shift/3,residual.shape)
        between=residual-shared
        Q=[qstat(x,fold=FOLD) for x in [residual,shared,between,shift]]
        np.testing.assert_allclose(Q[0]['corrected_sq'],Q[1]['corrected_sq']+Q[2]['corrected_sq'],atol=1.e-11)
        alternative=actual-same_position
        output[name]=dict(trios=TH,measured=stats(actual),constituent=stats(baseline),
              difference=stats(residual),joint=max_t(residual),net=stats(shift.squeeze(2)),
              all_RMS=Q[0],common_RMS=Q[1],cancelling_RMS=Q[2],net_RMS=Q[3],
              same_position_diff=stats(alternative),
              alternative_net_RMS=qstat(alternative.sum(2),fold=FOLD))
    return output

def sampling(x):
    h=x[:,:,:4];d=x[:,:,4:]
    summary={}
    for key,u in [('hom',h),('mix',d)]:
        summary[key]=dict(value=oracle(u,finite=True,labels=POL),
                 cost_of_it240=oracle(u,finite=True,labels=POL,reference=2),
                 learned_pair=oracle(u[:,[1,2]],labels=POL[1:3],finite=True),
                 selected=heldout(u),order_descriptive=order_defect(u.mean(0)))
    summary['from_hom']=heldout(d,what=Hproj(h))
    summary['law_value']=binary(h.mean(2),d.mean(2),finite=True)
    summary['common_order_descriptive']=order_defect(x.mean(0))
    return summary

def stability(x):
    output={}
    for s in np.unique(SLOT):
        select=SLOT==s
        d=x[select,:,4:]
        output[str(s)]=dict(n=len(d),
          mix=oracle(d,STRATA[select],labels=POL),
          gains=pairs_and_design(x[select],STRATA[select])['targets'])
    # Drop one full six-block group at a time as a sensitivity check on the empirical value.
    m=x[:,:,4:].mean(0)
    remove=np.stack([x[NG!=g,:,4:].mean(0) for g in GROUPS])
    plug=remove.max(1).mean(1)-remove.mean(2).max(1)
    return dict(per_device=output,leave_150_out_minmax=[float(plug.min()),float(plug.max())],
                full_means=m)
def scoring(x):
    out={}
    for k,v in x.items():
        if k in ('first','fourth'):continue
        h=v[:,:,:4]; d=v[:,:,4:]
        res=gap(d-Hproj(h))
        a=qstat(res,fold=FOLD)
        b=qstat(gap(d),fold=FOLD)
        out[k]=dict(units=k,hom=oracle(h),mix=oracle(d),
               law=binary(h.mean(2),d.mean(2)),
               signal=b,composition=a,averaged_table_performance=stats(v.mean(2)))
    # Report first/last probabilities as context. Ranks are favorable when smaller.
    for k in ['first','fourth']:
        out[k]=stats(x[k].mean(2))
    np.testing.assert_allclose(x['penalty'],70*x['rank']-180*x['fourth'])
    return out
def main():
    sc,r=load()
    measures_all=measures(sc,r)
    x=measures_all['rank']
    data=dict(policies=POL,lineups=TAB,targets=TARGETS,shape=sc.shape,rank_hash=array_hash(r))
    data['decisions']=sampling(x)
    data['panel']=pairs_and_design(x)
    data['edges']=breakdown(r)
    data['uniform']=composition_safety(x)
    data['marginal_law']=marginal_law_sensitivity(x)
    data['models']=compare_models(x)
    data['robust']=stability(x)
    data['scoring']=scoring(measures_all)
    data['bootstrap']=resample_check(x)
    tofile('main_results.json',data)
    with (REPORT/'main_means.csv').open('w',newline='',encoding='utf-8') as fp:
        out=csv.writer(fp)
        out.writerow(['policy','opponents','rank','rank_se','points','first','fourth'])
        est=data['panel']['seat_mean']
        for i,k in enumerate(POL):
            for j,t in enumerate(TAB):
                out.writerow([k,t,2.5-est['mean'][i,j],est['se'][i,j],
                     25000+measures_all['points'][:,i,j].mean(),measures_all['first'][:,i,j].mean(),measures_all['fourth'][:,i,j].mean()])
    print('Main cells',len(POL)*len(TAB),'games',r.size//4,'rank hash',data['rank_hash'])
    print('V(D)',data['decisions']['mix']['value'])
    print('J(H,D)',data['decisions']['law_value'])
    print('Branch and challenger',[(name,row['mix']['mean'],row['excess']['mean']) for name,row in data['panel']['targets'].items()])
if __name__=='__main__':main()
