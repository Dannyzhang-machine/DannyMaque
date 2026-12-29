"""Same-hand diagnostics on the existing held-out human decisions.

Pick one of the legal discard IDs uniformly, for a fixed decision and opponent.
The joint log score of (ID, outcome) factors into outcome and ID | outcome.
The common log k cancels in paired comparisons. Use identical clipping to
a1_information.py. The first component is the mean risk across available
tiles for this opponent. The second tests allocation within that menu.
"""
import numpy as np
from a1_decisions import d,boot,add,pergame,pairs,LEVELS
from a1_information import write,OUT
import csv
starts=np.r_[0,d.nlegal.cumsum()[:-1]]
def groups():
    t=d.t
    yield 'early',(t>=1)&(t<=6)
    yield 'middle',(t>=7)&(t<=12)
    yield 'late',t>=13
    yield 'all_draws',t>=1
    for i in range(1,19):
        yield ('t%02d'%i if i!=18 else 't18+'),(t==i if i!=18 else t>=18)
def parts(y,p,allowed=None):
    # Sum over IDs, retain position/opponent pairs inside the block.
    def reduce(x):return np.add.reduceat(x,ix,axis=0)
    def loss(t,p):return -np.log2(np.where(t,p,1-p))
    out=np.empty((len(starts),3,7))
    for r in range(0,len(starts),26000):
        end=min(len(starts),r+26000)
        sl=slice(starts[r],starts[end] if end<len(starts) else None)
        ix=starts[r:end]-starts[r]
        yes=y[sl]
        keep=np.ones_like(yes,dtype=bool) if allowed is None else allowed[sl]
        n=reduce(keep)
        h=reduce(yes & keep)
        dest=out[r:end]
        dest[:,:,0]=n
        for l in range(3):
            q=np.clip(p[sl,:,l].astype('d'),1.e-7,1-1.e-7)
            avg=np.clip(reduce(q*keep)/np.maximum(n,1),1.e-7,1-1.e-7)
            total=reduce(keep*loss(yes,q))
            level=-h*np.log2(avg)-(n-h)*np.log2(1-avg)
            dest[:,:,1+l]=level
            dest[:,:,4+l]=total-level
    return out
def analyze(key,m,reference,subset='all'):
    out=[]
    if subset=='declared':all_x=(m*d.ri[:,:,None]).sum(1)
    elif subset=='undeclared':all_x=(m*(~d.ri)[:,:,None]).sum(1)
    else:all_x=m.sum(1)
    if subset=='points_equal_decision':
        all_x=all_x/all_x[:,0:1]
    for group,mask in groups():
        if group.startswith('t') and subset!='all':continue
        if subset.startswith('points'):mask=mask&~d.fb
        x=all_x[mask]
        g=d.game[mask]
        z=boot(np.stack([pergame(g,u) for u in x.T],1))
        n=z[:,0]
        a=z[:,1:4]/n[:,None]
        b=z[:,4:7]/n[:,None]
        if subset=='all':
            ref=reference[key,group]
            assert int(ref['n'])==int(n[0])
            np.testing.assert_allclose([float(ref[k]) for k in ('L0','Lbag','L1')],a[0]+b[0],rtol=1.e-8)
        for i,j in pairs:
            da=a[:,i]-a[:,j]
            db=b[:,i]-b[:,j]
            delta=da+db
            row=dict(task=key,subset=subset,period=group,trials=int(n[0]),comparison=LEVELS[i]+'->'+LEVELS[j])
            for name,value in [('level',da),('within',db),('total',delta),('within_minus_level',db-da)]:
                add(row,name,value)
            if min(delta)>0:
                add(row,'within_pct',100*db/delta)
            out.append(row)
    return out
if __name__=='__main__':
    ref={(x['task'],x['period']):x for x in csv.DictReader(open(OUT/'bits.csv',encoding='utf-8-sig'))}
    rows=[]
    for key,y,p in [('wait',d.wt,d.wp),('ron',d.payment>0,d.rp)]:
        m=parts(y,p)
        for subset in ('all','undeclared','declared','points','points_equal_decision'):
            rows.extend(analyze(key,m,ref,subset))
        if key=='ron':
            rows.extend(analyze(key,parts(y,p,~d.safe),ref,'exclude_genbutsu'))
    write('within',rows)
    for r in rows:
        if r['period'] in ('early','middle','late') and r['comparison']!='L0->L1':
            print(r['task'],r['subset'],r['period'],r['comparison'],'milli-bits',
                  *(round(1000*r[k],4) for k in ('level','within','total')),
                  'within %',*(round(r.get(k,np.nan),2) for k in ('within_pct','within_pct_lo','within_pct_hi')))
