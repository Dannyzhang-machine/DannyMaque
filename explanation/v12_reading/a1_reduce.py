"""A1, post-processing only. Run on the data host. Cache a compact set of legal actions."""
from pathlib import Path
import json, hashlib, time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
D=ROOT/'explanation/runs/a_20261221/human_eval_v1/offline'
A=D.parent/'analysis_v1'
SRC=ROOT/'explanation/runs/paper_3090/human_data/index.json'
BASE=np.r_[np.arange(34),4,13,22]
LEVELS=['L0','L0_bag','L1']
# First four entries use the archived choices. The others are diagnostics.
NAMES=LEVELS+['oracle','attack','p0vB','pBv0','pBv1','p1vB','p0v1','p1v0','played']
CROSS=[(0,1),(1,0),(1,2),(2,1),(0,2),(2,0)]
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def choose(score,win,legal):
    top=legal&(score==np.where(legal,score,-np.inf).max(1,keepdims=True))
    return np.where(top,win,-np.inf).argmax(1)
def run():
    start=time.time()
    A.mkdir(exist_ok=True)
    meta=load(D/'complete.json'); c=load(D/'config.json'); checks=load(D/'sha256.json')
    assert meta['config_sha']==sha(D/'config.json') and c['input_index_sha']==sha(SRC)
    assert c['order']==NAMES[:4] and c['gamma']==1
    index=load(SRC)
    ids=c['source_ids']
    assert len(ids)==len(checks)==meta['games']==len(set(ids))==1030
    assert set(ids)=={i for i,r in enumerate(index) if r['split']=='test'}
    groups=np.array([any(s!='other_human' for s in index[i]['seats']) for i in ids])
    print('groups',groups.sum(),len(ids)-groups.sum(),flush=True)
    blocks={}; count=np.zeros(3,dtype='int64')
    for j,uid in enumerate(ids):
        file=D/'raw'/f'{uid:05d}.npz'
        assert sha(file)==checks[file.name]
        with np.load(file,allow_pickle=False) as f:r=dict(f)
        count+=r['counts']
        a=r['attack']; leg=r['legal']; y=r['pay']; w=r['win']
        n=len(a)
        assert (r['id'][:,0]==uid).all() and np.all(np.diff(r['id'][:,1])>0)
        assert (leg.sum(1)>1).all() and np.all(y>=0) and (r['tenpai']==r['waits'].any(2)).all()
        risk=r['risk']
        np.testing.assert_array_equal(risk[:,3],y.sum(1))
        p=[r[k+'_ron'] for k in LEVELS]; v=[r[k+'_payment'] for k in LEVELS]
        ch=r['choice']
        for k in range(4):
            if k<3:np.testing.assert_allclose((p[k]*v[k]).sum(1),risk[:,k],rtol=2e-6)
            np.testing.assert_array_equal(choose(a.astype('d')-risk[:,k],w,leg),ch[:,k])
        extra=[choose(a,w,leg)]+[choose(a.astype('d')-(p[i]*v[h]).sum(1),w,leg) for i,h in CROSS]+[r['id'][:,9]]
        ch=np.column_stack([ch]+extra).astype(np.int8)
        row=np.arange(n)
        assert leg[row[:,None],ch].all()
        ev=a[row[:,None],ch]
        loss=risk[row[:,None],3,ch]
        assert np.min((ev[:,3]-loss[:,3])[:,None]-(ev-loss))>=-0.01
        rr,kk=np.nonzero(leg)
        ix=(rr[:,None],np.arange(3),kk[:,None])
        ib=(rr[:,None],np.arange(3),BASE[kk,None])
        # One trial per legal ID and opponent. Every trial has its game and position.
        data=dict(game=np.full(n,j,np.int16),t=r['id'][:,7],sh=r['id'][:,8],declaration=r['id'][:,10].astype(bool),
                  event=r['id'][:,1],seat=r['id'][:,2],fb=r['fallback'],ann=r['announcement'],
                  ten=r['tenpai'],tp=np.stack([r[k+'_tenpai'] for k in LEVELS],2),
                  op=r['open_count'],ri=r['riichi'],choice=ch,ev=ev,loss=loss,nlegal=leg.sum(1).astype('i1'),
                  anydanger=(risk[:,3]>0).any(1),position=(rr+count[2]-n).astype('i4'),tile=kk.astype('i1'),
                  payment=y[ix],safe=r['safe'][ib],wt=r['waits'][ib],
                  wp=np.stack([r[k+'_waits'][ib] for k in LEVELS],2),
                  rp=np.stack([u[ix] for u in p],2),vp=np.stack([u[ix] for u in v],2),
                  est=risk[rr,:3,kk],real=risk[rr,3,kk],attack=a[rr,kk],win_tie=w[rr,kk])
        for k,z in data.items():blocks.setdefault(k,[]).append(z)
        if (j+1)%250==0:print('read',j+1,round(time.time()-start,1),flush=True)
    assert meta['counts']==count.tolist()
    arr={k:np.concatenate(z) for k,z in blocks.items()}
    arr['selected']=groups
    assert not np.any(arr['safe'] & (arr['payment']>0))
    for k in arr:
        if arr[k].dtype.kind=='f': assert np.isfinite(arr[k]).all()
    print('cache',count,'tiles',len(arr['tile']),'ron',np.count_nonzero(arr['payment']),
          'fb',arr['fb'].sum(),'ann',arr['ann'].sum(),flush=True)
    print('turn',np.unique(arr['t'],return_counts=True),'shanten',np.unique(arr['sh'],return_counts=True))
    for k,v in arr.items():np.save(A/(k+'.npy'),v,allow_pickle=False)
    info=dict(counts=count.tolist(),groups=[int(groups.sum()),int((~groups).sum())],
              config_sha=meta['config_sha'],manifest_sha=sha(D/'sha256.json'),games=ids,names=NAMES,
              sha_reduce=sha(Path(__file__)),verified=True)
    (A/'verified.json').write_text(json.dumps(info))
    print('DONE',round(time.time()-start,1))
if __name__=='__main__':run()
