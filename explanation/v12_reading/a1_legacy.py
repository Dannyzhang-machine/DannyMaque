"""Reconstruct the public inputs of the old payout formula at the exact logged decisions.
No play, simulation of future moves, training, or inference. Apply both amounts to identical archived probabilities.
"""
import time, os, json, tarfile, hashlib
from a1_decisions import d,A,averages,add,export,LEVELS,np
from a1_reduce import SRC,D,load,sha

def reconstruct(bounds):
    from positions import load_libriichi
    from common import _decode_bytes,opp_riichi_from_obs,opp_open_count_from_obs
    from reader import estimate_opponent_losses
    lib=load_libriichi()
    test=D.parent/'test.tar'
    cfg=load(D/'config.json')
    assert sha(test)==cfg['archive_sha'] and sha(SRC)==cfg['input_index_sha']
    idx=load(SRC); gids=cfg['source_ids']
    left,right=bounds
    old=np.zeros((len(d.game),3))
    with tarfile.open(test) as f:
        members={m.name[:-4]:m for m in f if m.name.endswith('.zst')}
        for j in range(left,right):
            gid=gids[j]
            r=idx[gid]
            b=f.extractfile(members[r['sha256']]).read()
            assert hashlib.sha256(b).hexdigest()==r['sha256']
            games=_decode_bytes(b,r['source'])
            lo,hi=np.searchsorted(d.game,[j,j+1])
            todo={}
            for s in range(lo,hi):
                i=d.event[s]
                while games[i-1]['type'] in ('dora','reach_accepted'):i-=1
                todo[i]=s
            states=[lib.state.PlayerState(i) for i in range(4)]
            batch=[]; ids=[]
            for i,event in enumerate(games):
                if i in todo:
                    s=todo[i]; st=states[d.seat[s]]
                    obs,mask=st._gpu_sp_staging(False)
                    assert mask[d.choice[s]].all() and mask[:37].sum()==d.nlegal[s]
                    if not batch and j%100==0:
                        full=st.encode_obs(4,False)[0]
                        np.testing.assert_array_equal(full[:870],obs[:870])
                    batch.append(obs[:870]);ids.append(s)
                    if len(batch)==96 or s==hi-1:
                        xb=np.stack(batch)
                        old[ids]=estimate_opponent_losses(xb)
                        assert np.array_equal(opp_riichi_from_obs(xb),d.ri[ids])
                        assert np.array_equal(opp_open_count_from_obs(xb),d.op[ids])
                        batch=[];ids=[]
                text=json.dumps({k:v for k,v in event.items() if k!='meta'},ensure_ascii=False)
                for st in states:st.update(text)
            if j%200==0:print(j,'checked',flush=True)
    lo,hi=np.searchsorted(d.game,[left,right])
    assert old[lo:hi].min()>=5200
    print('checked',left,right,flush=True)
    return old[lo:hi]

def rebuild():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    os.environ['OMP_PROC_BIND']='false'
    edges=np.linspace(0,len(d.selected),9,dtype=int)
    with ProcessPoolExecutor(8,mp_context=mp.get_context('fork')) as pool:
        old=np.concatenate(list(pool.map(reconstruct,zip(edges[:-1],edges[1:]))))
    assert old.shape==(len(d.game),3)
    np.save(A/'old.npy',old)
    return old

def compare(old,dest):
    rows=[]
    pos=d.position
    offsets=np.r_[0,np.cumsum(d.nlegal)[:-1]]
    pp,jj=np.nonzero(d.payment)
    g=d.game[pos[pp]]
    label=d.payment[pp,jj].astype('d')
    orig=old[pos[pp],jj]
    for k,name in enumerate(LEVELS):
        # Only replace payment. Same legal set, same tie-break, same unit weight.
        prior=(d.rp[:,:,k]*old[pos]).sum(1)
        score=d.attack-prior
        tie=score==np.maximum.reduceat(score,offsets)[pos]
        win=np.where(tie,d.win_tie,-np.inf)
        pick=np.minimum.reduceat(np.where(tie&(win==np.maximum.reduceat(win,offsets)[pos]),np.arange(len(pos)),len(pos)),offsets)
        assert (pos[pick]==np.arange(len(offsets))).all()
        v=d.vp[pp,jj,k].astype('d')
        for group,m in [('all',np.ones(len(d.t),bool)),('early',(d.t>=1)&(d.t<=6)),('middle',(d.t>=7)&(d.t<=12)),('late',d.t>=13),('riichi',d.ri.any(1)),('quiet',~d.ri.any(1))]:
            q=m[pos[pp]]
            me=orig[q]-label[q];ne=v[q]-label[q]
            row=dict(group=group,level=name,positive_n=len(me))
            e=averages(g[q],[abs(me),abs(ne),me*me,ne*ne,me,ne])
            for key,a,b in [('mae',*e[0:2]),('rmse',*np.sqrt(e[2:4])),('bias',*e[4:6])]:
                add(row,key+'_old',a);add(row,key+'_new',b);add(row,key+'_diff',b-a)
            ix=m[pos]
            g0=d.game[pos[ix]]
            e=averages(g0,[(prior[ix]-d.real[ix])**2,(d.est[ix,k].astype('d')-d.real[ix])**2])
            add(row,'risk_mse_old',e[0]);add(row,'risk_mse_new',e[1]);add(row,'risk_mse_diff',e[1]-e[0])
            ix=m&~d.fb
            row['decision_n']=ix.sum()
            a=d.attack[pick[ix]].astype('d')-d.ev[ix,k]
            l=d.real[pick[ix]].astype('d')-d.loss[ix,k]
            for key,val in zip(('switch','saved','cost','gain'),averages(d.game[ix],[d.tile[pick[ix]]!=d.choice[ix,k],l,a,l-a])):
                add(row,key,val)
            rows.append(row)
    export(dest,rows)
    print('complete',dest,len(rows))
if __name__=='__main__':
    old=np.load(A/'old.npy') if (A/'old.npy').exists() else rebuild()
    compare(old,'legacy')
    compare(np.full_like(old,5200.),'flat5200')
