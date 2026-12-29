"""Independent re-evaluation of the oracle limits from raw ranks, without the
general-purpose estimator or its covariance fit. Run after the corresponding analysis.
"""
import json, hashlib
from pathlib import Path
from itertools import product
import numpy as np
from scipy.stats import t as student
from common8 import REPORT
def assemble(stage):
    lens=8 if stage=='main' else 3
    val=np.zeros((4800,6,lens))
    filled=np.zeros(4800,dtype=int)
    device=np.zeros(4800,dtype=int)
    ids=[]
    for node in [25,70]:
        with np.load(REPORT/f'{stage}{node}.npz') as z:
            a=z['scores100']
            groups=z['groups'].tolist()
            assert a.shape==(len(groups),6,6,lens,25,4,4)
            for u,g in enumerate(groups):
                k=slice(150*g,150*g+150)
                for perm in range(6):
                    sc=a[u,perm]
                    # Compare the focal seat to each other seat. Earlier seat breaks a tie.
                    for rot in range(4):
                        for opp in range(4):
                            if opp==rot: continue
                            x=sc[:,:,:,rot,rot]
                            y=sc[:,:,:,rot,opp]
                            ahead=(x>y)|((x==y)&(rot<opp))
                            val[150*g+25*perm:150*g+25*(perm+1)]+=(ahead.transpose(2,0,1)-.5)/4
                ids.extend(range(int(z['seed'])+150*g,int(z['seed'])+150*g+150))
                device[k]=2 if node==70 else [0,1,0][g%3] if g!=29 else 1
                filled[k]+=1
    assert len(set(ids))==4800 and (filled==1).all()
    return val,device
def direct(a,groups):
    # For all schedules calculate a vector of paired increments per wall directly.
    n,p,k=a.shape
    labels=np.unique(groups)
    levels=[np.where(groups==label)[0] for label in labels]
    base=a.mean(2)
    u=v=-1
    fixed=a.mean(0).mean(1)
    plug=a.mean(0).max(0).mean()-fixed.max()
    delta=.05/p
    for plan in product(range(p),repeat=k):
        if len(set(plan))==1:
            u=max(0.,u)
            v=max(0.,v)
            continue
        reward=np.mean(np.stack([a[:,chosen,j] for j,chosen in enumerate(plan)]),0)
        diff=reward[:,None]-base
        est=diff.mean(0)
        parts=np.stack([np.cov(diff[idx],rowvar=False).diagonal()*len(idx)/n**2 for idx in levels])
        dfnum=parts.sum(0)**2
        dfden=sum(z*z/(len(i)-1) for z,i in zip(parts,levels))
        df=np.divide(dfnum,dfden,out=np.full(p,np.inf),where=dfden>0)
        hi=est+student.isf(delta,df)*np.sqrt(parts.sum(0))
        u=max(u,hi.min())
        scales=np.array([.13*np.sqrt(k/sum(int(c!=b) for c in plan)) for b in range(p)])
        prod=np.log(1.-scales*diff).sum(0)
        alt=(1.-np.exp((prod+np.log(delta))/n))/scales
        v=max(v,alt.min())
    return plug,u,v
def check(a,grp,r):
    vals=[r[k] for k in ('plugin','upper_t','upper_bounded')]
    np.testing.assert_allclose(direct(a,grp),vals,rtol=1e-8,atol=1e-11)
    return vals
def main(ext=False):
    vals,dev=assemble('main')
    q=json.loads((REPORT/'main_results.json').read_text())
    np.testing.assert_allclose(q['panel']['seat_mean']['mean'],vals.mean(0),atol=1e-11)
    st=dev*10+(np.arange(len(dev))//25)%6
    h=vals[:,:,:4]; d=vals[:,:,4:]
    res=dict(mixed=check(d,st,q['decisions']['mix']['value']),hom=check(h,st,q['decisions']['hom']['value']))
    law=np.stack([h.mean(2),d.mean(2)],2)
    res['J_HD']=check(law,st,q['decisions']['law_value']['J'])
    if ext:
        rep,other=assemble('repeat')
        np.testing.assert_array_equal(dev,other)
        r=json.loads((REPORT/'repeat_results.json').read_text())
        z=(law[:,:,0]+2*law[:,:,1])/3
        zr=np.stack([z,rep.mean(2)],axis=2)
        res['J_ZR']=check(zr,np.arange(4800)//25,r['rank']['ZR']['J'])
    print('independent verification passed',res)
    (REPORT/('crosscheck_all.json' if ext else 'crosscheck_main.json')).write_text(json.dumps(res,indent=1)+'\n')
if __name__=='__main__':
    import sys
    main('--repeat' in sys.argv)
