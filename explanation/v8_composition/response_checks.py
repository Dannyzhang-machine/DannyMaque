"""Analyze simultaneous replies to the same discards and fixed sequences.
Rows use one locally observed state. An action does NOT generate a new history.
Distributions over all 64 ordered opponent trios are integrated exactly.
"""
from common8 import *
from functools import lru_cache
from collections import Counter, defaultdict
import time
FAMILIES=['self','s42','dual','holdout']
ORD=list(it.product(range(4),repeat=3))
ROWS=np.array(ORD).T
K=np.array([len(set(o)) for o in ORD])
# Integer differences of probability masses. First 24*(H-D), then 36*(Z-R).
LAW=np.stack([6*(K==1)-(K==3),3*(K==1)+(K==3).astype(int)-(K==2)])
SCALE=np.array([24,36])
assert not LAW.sum(1).any()
np.testing.assert_array_equal(LAW.clip(min=0).sum(1),SCALE)
def distance(codes):
    """Use positive mass of the signed distribution on response classes."""
    _,bins=np.unique(codes,return_inverse=True)
    return np.array([int(np.bincount(bins.ravel(),weights=r).clip(min=0).sum()) for r in LAW])
def joint(codes):
    """Return integer TV numerators, common denominators 24 and 36."""
    if not codes:return np.array([0,0,0,0],int)
    codes=np.array(codes,dtype=np.int16)
    # For each ordered trio the complete sequence of response codes is one observation.
    def by_mode(q):
        _,inv=np.unique(codes[:,q,:].T,axis=0,return_inverse=True)
        return distance(inv)
    result=np.r_[by_mode(0),by_mode(1)]
    assert np.all(result[:2]>=result[2:])
    return result
def classify(a):
    # a[relative seat,roster]. 0..511 distinguish submitted response triples.
    raw=(a[0]-38)*64+(a[1]-38)*8+a[2]-38
    # Resolve the priority of responses only, retaining all winning seats.
    # 0 pass, 1..3 chi, 4..9 pon or open kan + actor, 11..17 ron mask.
    post=np.where(a[0]<=40,a[0]-37,0)
    for j in range(3):post=np.where((a[j]==41)|(a[j]==42),4+2*j+a[j]-41,post)
    winners=(np.array([1,2,4])[:,None]*(a==43)).sum(0)
    post=np.where(winners>0,10+winners,post)
    return np.stack([raw,post])
@lru_cache(None)
def table(key):
    actions=np.frombuffer(key,np.uint8).reshape(3,4).astype('i2')
    a=actions[np.arange(3)[:,None],ROWS]
    codes=classify(a)
    diff=np.concatenate([distance(v) for v in codes])
    assert (diff[:2]>=diff[2:]).all()
    return codes,diff

def check_identity(action,codes):
    # No eligible ron. Only player 0 can chi. Only one player can pon/open-kan.
    c=(action[0]<=40).astype(int)
    b=((action[1:]==41)|(action[1:]==42)).any(0).astype(int)
    # 24*(4/3)*population Cov among four types.
    change=2*(4*(c@b)-c.sum()*b.sum())
    pre,post=codes
    both=(c[ROWS[0]].astype(bool)&
        (b[ROWS[1]] if np.any((action[1]==41)|(action[1]==42)) else b[ROWS[2]]).astype(bool))
    # Use decoded triples to check simultaneous requests independently of actor order.
    triple=np.stack([pre//64,pre//8%8,pre%8])
    any_pon=((triple==3)|(triple==4)).any(0)
    actual=(triple[0]<3)&any_pon
    np.testing.assert_array_equal(actual,both)
    assert int(LAW[0]@actual)==change
    assert int(LAW[0]@((post>=1)&(post<=3)))==-change
    assert int(LAW[0]@(post>0))==-change
    assert int(LAW[0]@any_pon)==0
    return int(change)
@lru_cache(None)
def answer(raw):
    x=np.frombuffer(raw,np.uint8)
    mask=x[:3]
    a=x[3:].reshape(3,4)
    assert np.isin(a,[38,39,40,41,42,43,45]).all()
    assert (((mask&24)>0).sum()<=1) and not (mask[1:]&7).any()
    assert (mask<64).all()
    assert np.all((a==45)|(((1<<(a.astype(int)-38))&mask[:,None])!=0))
    known=(mask!=0)
    varying=(a!=a[:,:1]).any(1)
    assert not (varying&~known).any()
    n,m=int(known.sum()),int(varying.sum())
    ron=bool((mask&32).any())
    if not ron:assert n<=2
    codes,diff=table(raw[3:])
    if m<2:assert not diff.any()
    if m<3:assert diff[1]==diff[3]==0
    delta=None if ron else check_identity(a,codes)
    if not ron:assert diff[2]>=abs(delta) and diff[1]==diff[3]==0
    counts=np.zeros(20,dtype=np.int64)
    counts[0]=1
    counts[1+n]=1
    counts[5+m]=1
    counts[9:13]=diff
    counts[13:17]=(diff>0)
    if delta is not None:
        counts[17]=delta
        counts[18]=abs(delta)
        counts[19]=int(delta>0)-int(delta<0)
    return known,varying,ron,counts,codes

def group(rows):
    count=np.zeros(20,dtype=np.int64)
    if not rows:return count
    count[0]=1
    k=int(np.any([row[0] for row in rows],axis=0).sum())
    m=int(np.any([row[1] for row in rows],axis=0).sum())
    count[1+k]=count[5+m]=1
    diff=joint([row[-1] for row in rows if row[1].any()])
    if m<2:assert not diff.any()
    if m<3:assert diff[1]==diff[3]==0
    count[9:13]=diff
    count[13:17]=(diff>0)
    return count

BINS=['discard','no_ron','ron','no_ron_legal2','no_ron_vary2','hand','hand_no_ron','match','match_no_ron']
FIELDS=['n']+['legal'+str(i) for i in range(4)]+['responsive'+str(i) for i in range(4)]
FIELDS+=['raw_HD','raw_ZR','post_HD','post_ZR','nonzero_raw_HD','nonzero_raw_ZR','nonzero_post_HD','nonzero_post_ZR']
FIELDS+=['D_minus_H','absolute','signbalance']
DEN=np.r_[np.ones(9),SCALE,SCALE,np.ones(4),24,24,1]
assert len(FIELDS)==len(DEN)==20
def game(x):
    out=np.zeros((len(BINS),20),dtype=np.int64)
    hist=Counter()
    seq=defaultdict(list)
    for event in x:
        h,f=event[:2]
        t=answer(event[2:].tobytes())
        known,varying,ron,counts,codes=t
        out[0]+=counts
        out[1+int(ron)]+=counts
        if not ron:
            if counts[3]:out[3]+=counts
            if counts[7]:
                out[4]+=counts
                hist[int(counts[17])]+=1
        seq[(int(h),int(f))].append(t)
    for base,items in [(5,seq.values()),
            (7,[[v for (h,k),rows in seq.items() if k==f for v in rows] for f in range(4)])]:
        for rows in items:
            out[base]+=group(rows)
            out[base+1]+=group([z for z in rows if not z[2]])
    return out,hist,int(x[-1,0])+1

def describe(u,b=3000):
    vals=u.sum(0)
    ans={}
    for j,bucket in enumerate(BINS):
        v=vals[j]
        if v[0]==0:continue
        assert v[0]==v[1:5].sum()==v[5:9].sum()
        sample=b[:,j,0]>0
        est=v/DEN/v[0]
        boot=b[sample,j]/DEN/b[sample,j,0,None]
        ci=np.quantile(boot,[.025,.975],axis=0)
        cols=FIELDS[1:17] if bucket not in ['no_ron','no_ron_legal2','no_ron_vary2'] else FIELDS[1:]
        ans[bucket]=dict(n=int(v[0]),bootstrap_positive_n=int(sample.sum()),
             counts={key:int(v[k]) for k,key in enumerate(FIELDS[1:17],1)},
             estimates={key:dict(value=est[k],lo=ci[0,k],hi=ci[1,k]) for k,key in enumerate(cols,1)})
    return ans

def load_archive():
    meta=readjson(REPORT/'response_metadata.json')
    assert meta['plan']==digest(REPORT/'response_plan.md')
    assert meta['identity']==digest(REPORT/'response_identity.md')
    path=REPORT/'responses.npz'
    assert digest(path)==meta['sha256']
    with np.load(path,allow_pickle=False) as d:
        assert d['policies'].tolist()==list(OPP)
        length=d['lengths']
        rows=d['records']
        ids=d['ids']
        assert len(length)==len(ids)==2617 and rows.shape==(length.sum(),17)
        assert len(np.unique(ids[:,1]))==628
    return meta,ids,length,rows
def run():
    start=time.time()
    meta,ids,length,rows=load_archive()
    byseed=defaultdict(lambda:np.zeros((len(BINS),20),dtype=np.int64))
    hist=[Counter() for _ in FAMILIES]
    hands=np.zeros(len(FAMILIES),int)
    begin=0
    for idx,((k,s,game_id),n) in enumerate(zip(ids,length)):
        x=rows[begin:begin+n]
        begin+=n
        out,vals,m=game(x)
        byseed[k,s]+=out
        hist[k].update(vals)
        hands[k]+=m
        if (idx+1)%400==0:print('Processed',idx+1,'seconds',round(time.time()-start,2),flush=True)
    assert begin==len(rows)
    d={}
    counts=[]
    boots=[]
    B=3000
    rng=np.random.default_rng(4171206)
    allh=Counter()
    for k,key in enumerate(FAMILIES):
        u=np.stack([v for (source,seed),v in byseed.items() if source==k])
        Bn=len(u)
        bootstrap=(rng.multinomial(Bn,[1/Bn]*Bn,size=B).astype(float)@u.reshape(len(u),-1)).reshape(B,len(BINS),20)
        d[key]=describe(u,bootstrap)
        d[key]['signed_numerators_on_sensitive']=dict(sorted(hist[k].items()))
        allh.update(hist[k])
        counts.append(u)
        boots.append(bootstrap)
    u=np.concatenate(counts)
    v=u.sum(0)
    d['all']=describe(u,sum(boots))
    d['all']['signed_numerators_on_sensitive']=dict(sorted(allh.items()))
    assert v[0,0]==len(rows)
    assert np.array_equal(v[0],v[1]+v[2])
    assert sum(allh.values())==v[4,0]==v[1,7]
    assert sum(x*y for x,y in allh.items())==v[1,17]
    missed=dict(hand=4*hands.sum()-v[5,0],hand_no_ron=4*hands.sum()-v[6,0],
                match=len(length)*4-v[7,0],match_no_ron=len(length)*4-v[8,0])
    assert all(n>=0 for n in missed.values())
    tofile('response_results.json',dict(metadata=meta,hands=hands,blank=missed,denominators=DEN,
            labels=FIELDS,bootstrap=B,summary=d,cached_actions=table.cache_info().currsize))
    print('Passed. Total',v[:,0],'Missing',missed,'seconds',round(time.time()-start,2))
    for k in BINS:
        print(k, {t:round(row['value'],8) for t,row in d['all'][k]['estimates'].items() if t in FIELDS[9:13]+['D_minus_H']})
if __name__=='__main__':run()
