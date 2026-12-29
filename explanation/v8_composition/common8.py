"""Load, reconstruct and independently verify the balanced comparison data.
Only the compact archives are used. No mahjong or deep-learning packages required.
"""
from pathlib import Path
import itertools as it
import json,hashlib
import numpy as np
from scipy.stats import t as student, norm
import layout8 as first
import layout_repeat as more

HERE=Path(__file__).resolve().parent
REPORT=HERE if (HERE/'pilot.py').exists() and (HERE/'protocol.md').is_file() else HERE.parents[1]/'docs/reports/20261217-composition'
POL,OPP=first.POL,first.OPP
TH=tuple(it.combinations(range(4),3))
PAIRS=list(it.combinations(range(len(POL)),2))
TARGETS={'branch':(1,2),'specialist':(0,3)}
N=4800
GROUPS=np.arange(32)
BLOCK=np.arange(N)//25
NG=BLOCK//6
SLOT=np.array([more.device(i)[0]*10+more.device(i)[1] for i in NG])
STRATA=SLOT*10+BLOCK%6
FOLD=np.array([g in {p[1] for p in more.pairs()} for g in NG])
assert FOLD.sum()==N/2
TAB=[''.join('ABCD'[i] for i in tr) for tr in first.T]
RTAB=[(d,d,e) for d in range(4) for e in range(4) if e!=d]
ALLT=list(first.T)+RTAB
CODES=[''.join('ABCD'[i] for i in tr) for tr in ALLT]
GRID1=np.array([[tuple(t[j] for j in first.PERM[i%6]) for t in first.T] for i in range(192)])
GRID2=np.array([more.GRID[i] for i in range(192)])
def tofile(name,out):
    def conv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(str(type(x)))
    (REPORT/name).write_text(json.dumps(out,indent=1,default=conv,allow_nan=False)+'\n',encoding='utf-8')
def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def readjson(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ranks(sc):
    # Independently count how many opponents beat each seat, including tie-breaks.
    out=np.empty(sc.shape,np.int8)
    for i in range(4):
        focal=sc[...,i,None]
        out[...,i]=(sc>focal).sum(-1)+(sc[...,:i]==focal).sum(-1)
    return out

def load(mode='main'):
    assert mode in ['main','repeat']
    law=first if mode=='main' else more
    mat=np.empty((32,6,6,len(law.T),25,4,4),np.int16)
    proto=digest(REPORT/('protocol.md' if mode=='main' else 'third_order_plan.md'))
    allgroups=[]
    wm=[]
    for node in [25,70]:
        z=REPORT/f'{mode}{node}.npz'
        meta=readjson(REPORT/f'{mode}{node}.json')
        assert digest(z)==meta['sha256']
        with np.load(z,allow_pickle=False) as d:
            g=d['groups'].tolist()
            assert g==[int(k) for k in range(32) if more.device(k)[0]==node]
            assert g==meta['groups']
            assert int(d['node'])==node and str(d['mode'])==mode
            assert str(d['protocol'])==meta['protocol']==proto
            assert int(d['seed'])==2612178000 and int(d['key'])==0x56384331
            wm.append(d['weight_hashes'].tolist())
            mat[g]=d['scores100']
            allgroups.extend(g)
        # Check that every cell is paired within hardware and produced once.
        anch=meta['anchors']
        assert [(a,b) for a,b,*_ in anch]==[(6*i+j,c) for i in g for j in range(6) for c in range(6*len(law.T))]
        for a,cell,t0,t1,slot,tag in anch:
            assert t1>=t0 and a//6 in meta['configs'][tag]['groups'][str(more.device(a//6)[1])]
            assert meta['configs'][tag]['started']<=t0+1
            assert tag in meta['configs']
    assert wm[0]==wm[1] and sorted(allgroups)==list(range(32))
    # [seed, policy, trio, rotation, absolute seat]
    sc=mat.transpose(0,1,4,2,3,5,6).reshape(N,6,len(law.T),4,4).astype('i4')*100
    assert np.all(sc.sum(-1)==100000)
    r=ranks(sc)
    np.testing.assert_array_equal(np.argsort(np.argsort(-sc,axis=-1,kind='stable'),axis=-1),r)
    # Convert absolute seat to role (focal, left, across, right).
    relative=(np.arange(4)[:,None]+np.arange(4)[None,:])%4
    pick=lambda a: np.take_along_axis(a,relative[None,None,None,:,:],axis=-1)
    sc=pick(sc)
    r=pick(r)
    assert np.all(np.sort(r,axis=-1)==np.arange(4))
    for fold in [0,1]:
        if mode=='main':
            for j in range(4,8):
                _,count=np.unique(GRID1[BLOCK[FOLD==fold],j],axis=0,return_counts=True)
                np.testing.assert_array_equal(count,np.repeat(400,6))
    if mode=='repeat':
        v,c=np.unique(GRID2[BLOCK].reshape(-1,3),axis=0,return_counts=True)
        assert len(v)==36 and all(len(set(x))==2 for x in v)
        np.testing.assert_array_equal(c,np.repeat(400,36))
    return sc,r
def measures(sc,r):
    pts=sc[...,0]
    k=r[...,0]
    paid=np.array([135,65,-5,-255])
    rho=1.5-k
    return {'rank':rho.mean(-1),'points':(pts-25000.).mean(-1),
        'fourth':(k==3).mean(-1),'first':(k==0).mean(-1),
        'penalty':(70*rho-180*(k==3)).mean(-1),
        'ladder':(paid[k]-((25000-pts)//1000)).mean(-1)}
def groups_of(st):
    return [np.flatnonzero(st==k) for k in np.unique(st)]
def centered(a,st=STRATA):
    x=np.empty_like(a,dtype=float)
    for ids in groups_of(st):
        assert len(ids)>1
        sub=a[ids]
        x[ids]=(sub-sub.mean(0))*np.sqrt(len(ids)/(len(ids)-1))
    return x
def moments(a,st=STRATA):
    # Mean and covariance of the mean. Rows have equal weight,
    # conditional means may vary with the assigned device and seat permutation.
    a=a.reshape(len(a),-1)
    assert len(st)==len(a)
    z=centered(a,st)/len(a)
    return a.mean(0),z.T@z
def stats(d,st=STRATA,alpha=.05):
    n=len(d)
    assert n==len(st)
    ids=groups_of(st)
    mu=d.mean(0)
    v=np.array([d[i].var(0,ddof=1)*len(i)/n**2 for i in ids])
    se=v.sum(0)**.5
    df=se**4/np.maximum(1e-120,sum(part**2/(len(i)-1) for part,i in zip(v,ids)))
    df=np.where(se>0,df,np.inf)
    rad=student.ppf(1-alpha/2,df)*se
    return dict(mean=mu,se=se,lo=mu-rad,hi=mu+rad,alpha=alpha)
def max_t(a,st=STRATA,alpha=.05,draws=10000,seed=50317):
    # Gaussian multiplier approximation with the empirical, jointly paired covariance.
    # Separate from the nonparametric wall bootstrap in the replicate checks.
    mu,cov=moments(a,st)
    std=np.sqrt(np.maximum(0,np.diag(cov)))
    factor=np.where(std>1e-12,std,1.)
    unit=cov/factor[None,:]/factor[:,None]
    e,Q=np.linalg.eigh(unit)
    tr=(Q*np.sqrt(e.clip(min=0))).T
    rng=np.random.default_rng(seed)
    z=rng.standard_normal((draws,len(mu)))@tr
    q=float(np.quantile(np.abs(z).max(axis=1),1-alpha))
    return dict(estimate=mu,half_width=std*q,q=q,alpha=alpha,lo=mu-std*q,hi=mu+std*q)
def stack_data(main,rep):
    # 192 block design. At any wall 3 different R rosters are observed.
    # Zero filling and multiplying by four gives unbiased full-panel means
    # under equal block weights. The sampling correction must use BLOCK strata.
    assert main.shape==(N,6,8) and rep.shape==(N,6,3)
    z=np.zeros((N,6,12))
    for i,rows in enumerate(GRID2):
        for j,row in enumerate(rows):
            key=next(t for t,x in enumerate(RTAB) if sorted(x)==sorted(row))
            z[25*i:25*(i+1),:,key]=4*rep[25*i:25*(i+1),:,j]
    np.testing.assert_allclose(z.mean(2),rep.mean(2),atol=1e-12)
    return np.concatenate([main,z],2)
