"""Counterfactual eligibility interventions and information sets in the enumerated game."""
from kuhn_exact import *
from pathlib import Path
import json
here=Path(__file__).resolve().parent
REPORT=here if (here/'kuhn_benchmark.json').is_file() else here.parents[1]/'docs/reports/20261217-composition'
idx=lambda x:MULTI.index((x,x,x))
def bonus(r):
    pairs=r[...,2:].reshape(4,5,7,2).max(-1)
    initial=(pairs*(~PREV_CHECK)).sum(-1)
    cont=(pairs*PREV_CHECK).sum(-1)
    return r[...,1],r[...,0]+cont,initial

def split(A,B,low):
    a1,a0,a2=bonus(A)
    b1,b0,b2=bonus(B)
    c1,c0,c2=bonus(A+B)
    def val(u,v):
        v0=np.maximum(u,v)
        v0[:,:low]=v[:,:low]
        return v0
    # Reveal first for the reactive decisions after our check, then for the opening bet.
    first=val(a1,a0)+val(b1,b0)-val(a1+b1,a0+b0)
    after=val(a1+b1,a0+b0)-val(c1,c0)
    pre=a2+b2-c2
    arr=np.asarray([first,after,pre])
    assert np.all(arr>=0)
    assert arr.sum()==br(A,low)+br(B,low)-br(A+B,low)
    return arr
def compare(rule,coef,low,ids):
    rows=[]
    for x in ids:
        hom=coef[[idx(i) for i in x]].sum(0)
        dist=coef[[MULTI.index(t) for t in it.combinations(x,3)]].sum(0)
        z=split(hom,dist,low)
        rows.append(z)
    a=np.asarray(rows)
    den=DEN*6*4*2
    part=a.sum((2,3))/den
    return dict(stages=['own_opening','response_after_own_check','facing_previous_bet'],
                value=part.sum(1).mean(),min_J=part.sum(1).min(),max_J=part.sum(1).max(),
                positive=int((part.sum(1)>0).sum()),means=part.mean(0).tolist(),
                by_card=(a.sum((1,2)).mean(0)/den).tolist(),
                by_group=part.sum(1).tolist(),stage_by_card=(a.sum(2).mean(0)/den).tolist())
def main():
    ids=list(it.combinations(range(7),4))
    results={}
    # Same seven primitive policies. The intervention is applied only to
    # the side named. All legal focal continuations remain available.
    for rule in ['standard','restricted','fee']:
        tab=aggregate(coefficients(rule))
        for low in [0,3]:
            key=rule+'_'+str(low)
            results[key]={}
            for k in [0,1]:
                out=compare(rule,tab[...,k],low,ids)
                results[key][UTYPES[k]]=out
                print(key,UTYPES[k],round(out['value'],7),np.round(out['means'],7),np.round(out['by_card'],6),flush=True)
    for u in UTYPES[:2]:
        std=np.array(results['standard_0'][u]['by_group'])
        for which in ['standard_3','restricted_0','restricted_3','fee_0']:
            d=std-np.array(results[which][u]['by_group'])
            results[which][u]['standard_minus_variant']=dict(
                decreased=int((d>1e-12).sum()),increased=int((d< -1e-12).sum()),
                unchanged=int((np.abs(d)<=1e-12).sum()),mean=d.mean())
    (REPORT/'kuhn_factorial.json').write_text(json.dumps(dict(groups=ids,rules=results),indent=1)+'\n')
if __name__=='__main__':main()
