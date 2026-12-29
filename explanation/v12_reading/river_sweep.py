"""Tradeoff paths for the original frozen readers. No policy sees the audit labels.
Usage from the replay host: python3 explanation/v12_reading/river_sweep.py
"""
from hand_paths import O,D,A,load,sha,np,json,time
from hand_decisions import best
from pathlib import Path
import multiprocessing as mp
V=D/'river_audit'
T=V/'tradeoff'
levels=['L0','L0_bag','L1']
# The grid is identical across readers. Extra nodes reproduce prior matched choices.
grid=np.unique(np.r_[0.,2.**(np.arange(-96,97)/12),.8784098625183105,.7889037132263184])
fields=['cost','loss','count_ron','public_cost','original_ron','original_safe','extra_ron','rescued','unsearched',
        'giving_cost_danger','giving_cost_safe','loss_attack_bad','loss_attack_safe','lost_if_saved','new_loss','public_cost_bad','public_cost_safe']
def prepare():
    global source,curve,select
    cfg=load(O/'config.json'); audit=load(V/'run_verified.json')
    assert len(cfg['source_ids'])==len(audit['files'])==1030 and cfg['order'][:3]==levels
    checks=load(O/'sha256.json')
    acc=[]
    d=np.load(A/'decisions.npz');sel=d['selected'][~d['fallback']]
    for i,u in enumerate(cfg['source_ids']):
        f='%05d.npz'%u
        assert sha(O/'raw'/f)==checks[f] and sha(V/'raw'/f)==audit['files'][i]['sha256']
        with np.load(O/'raw'/f) as z,np.load(V/'raw'/f) as a:
            m=~z['fallback'];n=int(m.sum())
            assert (a['id']==z['id'][m]).all()
            leg=z['legal'][m];ev=z['ev'][m].astype('d');win=z['win'][m]
            risk=z['risk'][m,:3]
            pay=z['pay'][m].sum(1)
            base=np.r_[np.arange(34),4,13,22]
            checked=a['hid'][:,base];scored=a['searched'][:,base]
            notsafe=~z['safe'][m][:,:,base]
            ctl=np.stack([(z[k+'_ron'][m]*z[k+'_payment'][m]*notsafe).sum(1) for k in levels],1)
            assert np.array_equal(a['choice'],z['choice'][m,:3])
            assert all(np.array_equal(best(ev-risk[:,j],leg,win),a['choice'][:,j]) for j in range(3))
            assert np.all((pay>0)==(z['risk'][m,3]>0))
            # row order gives exact tie-breaking by win probability, then original action id.
            order=np.lexsort((-win.astype(float),-np.where(leg,ev,-np.inf)),axis=1)[:,:14]
            k=np.arange(n)[:,None]
            assert (leg.sum(1)<=14).all()
            assert np.array_equal(best(ev,leg,win),order[:,0])
            take=lambda v:v[k,order]
            scores=np.stack([take(v) for v in [leg,ev,win,pay,checked,scored,*risk.transpose(1,0,2),*ctl.transpose(1,0,2)]])
            acc.append(scores)
    size=np.array([x.shape[1] for x in acc])
    source=np.concatenate(acc,axis=1);del acc
    assert size.sum()==437899
    game=np.repeat(np.arange(len(size)),size)
    assert np.array_equal(game,d['game'][~d['fallback']])
    select=sel[np.cumsum(size)-1]
    assert select.sum()==530
    T.mkdir(exist_ok=True)
    np.savez(T/'source_size.npz',size=size,select=select)
    return size,game
def solve(k):
    leg,ev,win,pay,audit,scored=source[:6]
    legal=leg>0
    risk=source[6+k]
    # prune any candidate strictly dominated by an earlier, higher offensive value
    # with weakly smaller risk, or by identical offense with smaller risk.
    # Equal-risk/EV ties are already sorted by win and action id.
    ok=legal.copy()
    ok[:,1:]&=risk[:,1:]<np.minimum.accumulate(risk[:,:-1],1)
    rr,cc=np.nonzero(ok)
    ar=np.arange(len(ok));start=np.flatnonzero(cc==0)
    assert np.array_equal(rr[start],ar)
    ab=pay[:,0];bad=ab>0
    top=np.max(np.where(legal,audit,-np.inf),axis=1)
    d0=ev[rr,cc];v=risk[rr,cc]
    chart=[];actions=[]
    # Exact segment maximum; keep full tie rule at grid nodes with duplicate best scores.
    for t in grid:
        if t==0:
            a=np.zeros(len(ar),int)
        else:
            val=d0-t*v
            hi=np.maximum.reduceat(val,start)
            a=cc[np.minimum.reduceat(np.where(val==hi[rr],np.arange(len(rr)),len(rr)),start)]
            tie=np.add.reduceat((val==hi[rr]).astype(np.int32),start)>1
            if tie.any():a[tie]=best(ev[tie]-t*risk[tie],legal[tie],win[tie])
        if t in (1.,0.,.125,4.,32.,.8784098625183105,.7889037132263184,256.):
            assert np.array_equal(a,best(ev-t*risk,legal,win)),(k,t)
        loss=pay[ar,a];cost=top-audit[ar,a];given=ev[:,0]-ev[ar,a]
        prevented=bad&(loss==0);created=~bad&(loss>0)
        delta=audit[:,0]-audit[ar,a]
        data=[cost,loss,loss>0,given,bad,~bad,created,prevented,scored[ar,a]==0,
              delta*bad,delta*(~bad),loss*bad,loss*(~bad),ab*prevented,loss*created,given*bad,given*(~bad)]
        chart.append(np.stack([np.add.reduceat(z,offset) for z in data],1))
        actions.append(a.astype(np.int8))
    result=np.stack(chart)
    np.savez_compressed(T/f'level{k}.npz',totals=result,actions=np.stack(actions))
    print('done',k,len(rr),np.round(result[np.searchsorted(grid,1)].sum(0)[:4]/len(ar),4),flush=True)
if __name__=='__main__':
    start=time.time()
    size,game=prepare();offset=np.r_[0,np.cumsum(size)[:-1]]
    (T/'config.json').write_text(json.dumps(dict(code=sha(Path(__file__)),fields=fields,grid=grid.tolist(),levels=levels,
       verified=sha(V/'run_verified.json'),before=sha(O/'config.json'),games=len(size),n=len(game),control='levels 3..5: zero risk per opponent on their own past discards',action='zero based column sorted by public attack, then win, then id'),indent=2))
    print('aligned',len(game),'seconds',time.time()-start,flush=True)
    with mp.get_context('fork').Pool(6) as pool:pool.map(solve,range(6))
    print('seconds',time.time()-start,flush=True)
