"""Value-of-information upper bound over every direct discard after a draw.
Working with archived action codes only. Does not require neural inference.
"""
from common8 import *
from response_checks import answer,FAMILIES
from functools import lru_cache

SCALE=np.array([24,36,24,36])
TAGS=['submitted_HD','submitted_ZR','priority_HD','priority_ZR']
COLS=['decisions','options','retained_by_screen','multiple','joint_ron_candidates','multiple_responsive','three_responsive',
       'shared_originals','original_action_disagreements','states_with_multiple_responders','matched_original_decisions']
OFF=len(COLS)
MEAS=['nonzero_options','sensitive_decisions','maximum','sum_of_two','at_least_two','same_observed_options']
def game(a,b,ref,xcheck):
    # Join the old-discard archive without using its actual outcomes as labels.
    assert (a[:,2]>=2).all() and (a[:,2]>=a[:,3]).all() and (a[:,3]>=a[:,4]).all()
    assert np.array_equal(a[:,4],np.bincount(b[:,0],minlength=len(a)))
    orig=b[:,1]>=0
    c=b[orig]
    assert np.array_equal(c[:,1],a[c[:,0],5])
    assert np.array_equal(ref[c[:,1],:2],a[c[:,0],:2])
    assert np.array_equal(ref[c[:,1],2:5],c[:,2:5])
    agree=np.count_nonzero(ref[c[:,1],5:]!=c[:,5:])
    assert list(xcheck)==[len(c),agree]
    assert ((b[:,2:5]!=0).sum(1)>=2).all()
    # For each state retain the two largest distances across legal moves,
    # with zeros for every move on which at most one seat can react.
    first=np.zeros((len(a),4),int)
    second=np.zeros_like(first)
    seen=np.zeros(4,int)
    original_positive=np.zeros(4,int)
    sensitive=0
    multival=0
    for row in b:
        pos=int(row[0])
        known,changing,ron,counts,codes=answer(row[2:].astype('u1').tobytes())
        d=counts[9:13]
        if not ron:
            # Complete matched response law contracts by at least a factor 2
            # when simultaneous nonwinning requests are priority-resolved.
            assert 2*d[2]<=d[0]
        sensitive+=int(changing.sum()>=2)
        multival+=int(changing.sum()==3)
        if row[1]>=0:original_positive+=(d>0)
        seen+=(d>0)
        second[pos]=np.maximum(second[pos],np.minimum(first[pos],d))
        first[pos]=np.maximum(first[pos],d)
    both=first+second
    assert np.all(first>=second) and np.all(first.max(0)<=SCALE)
    base=[len(a),a[:,2].sum(),a[:,3].sum(),len(b),np.any((b[:,2:5]&32)>0,axis=1).sum(),
          sensitive,multival,len(c),agree,np.sum(a[:,4]>0),np.sum(a[:,5]>=0)]
    tmp=np.stack([seen,(first>0).sum(0),first.sum(0),both.sum(0),(second>0).sum(0),
                   original_positive],axis=1)
    return np.r_[base,tmp.ravel()].astype(np.int64)

def totals(z):
    x=np.asarray(z,dtype=float)
    k=x[...,0,None]
    n=x[...,1,None]
    u=x[...,OFF:].reshape(*x.shape[:-1],4,len(MEAS))
    return np.stack([u[...,0]/n,u[...,1]/k,u[...,2]/(SCALE*k),u[...,3]/(SCALE*k),
             u[...,3]/(4*SCALE*k),u[...,4]/k,u[...,5]/np.maximum(1,x[...,10,None])],axis=-1)

def describe(x,b):
    agg=x.sum(0)
    point=totals(agg)
    L,U=np.quantile(totals(b),[.025,.975],axis=0)
    record={k:int(v) for k,v in zip(COLS,agg[:OFF])}
    out={}
    for i,k in enumerate(TAGS):
        rownames=['per_option','per_decision','average_max','gap_bound','information_bound','two_or_more','recorded']
        tab={v:dict(estimate=point[i,j],lo=L[i,j],hi=U[i,j]) for j,v in enumerate(rownames)}
        raw=agg[OFF:].reshape(4,-1)[i]
        out[k]=dict(count_nonzero_options=raw[0],count_nonzero_decisions=raw[1],
           count_multi_nonzero=raw[4],count_recorded=raw[5],stats=tab)
    return dict(counts=record,bindings=out)
def loadfiles():
    meta=readjson(REPORT/'discard_metadata.json')
    archive=REPORT/'discard.npz'
    assert digest(archive)==meta['archive'] and digest(REPORT/'discard_plan.md')==meta['protocol']
    with np.load(archive,allow_pickle=False) as z:
        assert str(z['protocol'])==meta['protocol']
        assert str(z['reference'])==meta['reference']==digest(REPORT/'responses.npz')
        ids=z['ids']
        a=z['decisions']
        b=z['replies']
    with np.load(REPORT/'responses.npz',allow_pickle=False) as z:
        assert np.array_equal(ids[:,:3],z['ids'])
        ref=z['records']
        size=z['lengths']
    assert len(ids)==2617 and len(np.unique(ids[:,1]))==628
    assert len(a)==meta['decisions'] and len(b)==meta['replies']
    return ids,a,b,ref,size
def run():
    ids,a,b,ref,size=loadfiles()
    offsets=np.zeros(3,int)
    byseed={}
    for (src,seed,idx,nr,nb,obs,err),nold in zip(ids,size):
        u,v,w=offsets
        y=game(a[u:u+nr],b[v:v+nb],ref[w:w+nold],[obs,err])
        byseed[src,seed]=byseed.get((src,seed),0)+y
        offsets+=np.array([nr,nb,nold])
    np.testing.assert_array_equal(offsets,[len(a),len(b),len(ref)])
    rows=[]
    bs=[]
    out={}
    rng=np.random.default_rng(2612186)
    for i,key in enumerate(FAMILIES):
        cluster=np.stack([v for (s,t),v in byseed.items() if s==i])
        n=len(cluster)
        z=rng.multinomial(n,[1./n]*n,size=5000).astype(float)@cluster
        rows.append(cluster);bs.append(z)
        out[key]=describe(cluster,z)
    out['all']=describe(np.concatenate(rows),sum(bs))
    tofile('discard_results.json',out)
    print('verified',out['all'])
if __name__=='__main__':run()
