"""Read games without modifying them. Labels use only immediate legal ron (pre-ura)."""
import os,sys,json,time,random,hashlib,tarfile,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'explanation/runs/a_20261221'
os.environ.setdefault('A_NATIVE',str(OUT/'native'/('libriichi.pyd' if os.name=='nt' else 'libriichi.so')))
from arena_run import load_libriichi,stable,START,save,np
from common import TILES,BASE,events,iter_tar_games,opp_riichi_from_obs,opp_open_count_from_obs,genbutsu_from_obs
from tables import discard_values

def encode(log,who,seed,rotation,kind):
    lib=load_libriichi()
    states=[lib.state.PlayerState(i) for i in range(4)]
    rng=random.Random(stable('A-v12',kind,seed,rotation))
    origin=-1
    candidates=[]
    out=[]
    for idx,e in enumerate(log):
        what=e['type']
        if what=='start_kyoku':
            origin=idx
        if what=='dahai' and (who is None or who==e['actor']):
            actor=e['actor']
            st=states[actor]
            if not st.self_riichi_declared and log[idx-1]['type'] in ('tsumo','pon','chi'):
                if kind=='train' or kind=='human_train':
                    # Skip observation encoding for targetless positions.
                    take=any(any(states[t].waits) and not states[t].at_furiten for t in range(4) if t!=actor)
                else:
                    take=(kind=='probe' or rng.random() < .25)
                if take:
                    obs,mask=st.encode_obs(4,False)
                    legal=np.flatnonzero(mask[:37]).tolist()
                    if len(set(BASE[legal]))>=2 and not mask[43]:
                        opp=[states[(actor+j)%4] for j in range(1,4)]
                        pay=np.asarray([s.a_ron(actor,legal) for s in opp],dtype=np.int32)
                        if not kind.endswith('train') or pay.any():
                            ev,win,outs=discard_values(obs)
                            row=dict(id=np.asarray([seed,rotation,idx,actor,origin,st.at_turn,st.shanten,st.honba],np.int64),
                                mask=mask,obs=obs.astype(np.float16),pay=pay,
                                waits=np.asarray([s.waits for s in opp],np.bool_),ev=ev,win=win,outs=outs)
                            if kind=='probe':
                                candidates.append(row)
                            else:out.append(row)
        raw=json.dumps({k:v for k,v in e.items() if k!='meta'},separators=(',',':'),ensure_ascii=False)
        for state in states:state.update(raw)
    if kind=='probe':
        if not candidates:raise RuntimeError(('no eligible decision',seed,rotation))
        pick=rng.choice(candidates)
        pick['eligible']=len(candidates)
        out=[pick]
    return out

def packed(path,rows,**extra):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]},**extra)
    tmp.replace(path)

def process(kind,offset,end,step,wait):
    dest=OUT/'samples'/kind
    dest.mkdir(parents=True,exist_ok=True)
    done=dest/'done.json'
    lib=load_libriichi()
    assert hasattr(lib.state.PlayerState,'a_ron')
    if kind.startswith('human'):
        year_list=[2024,2025] if kind.endswith('train') else [2026]
        def each():
            for year in year_list:
                tar=ROOT/'training/data/pretrain_data/raw'/f'tenhou-houou-{year}.tar'
                for j,(_,digest,log) in enumerate(iter_tar_games(tar,limit=end//len(year_list))):
                    yield year*1000000+j,-1,log,digest
        it=iter(each())
    n=0
    for lo in range(offset,end,step):
        path=dest/f'{lo:05d}.npz'
        hi=min(end,lo+step)
        if path.exists():
            if kind.startswith('human'):
                for _ in range(lo,hi):next(it)
            continue
        tic=time.monotonic()
        acc=[];ids=[]
        if kind.startswith('human'):
            for i in range(lo,hi):
                sid,rot,log,digest=next(it)
                ids.append(digest)
                acc.extend(encode(log,None,sid,rot,kind))
        else:
            batch=96 if kind=='train' else 144
            for i in range(lo,hi):
                src=OUT/kind/'pi0'
                b=i//batch*batch
                marker=src/f'{b:05d}-{b+batch:05d}.json'
                while not marker.exists():
                    if not wait or time.monotonic()-tic>7200:raise RuntimeError(f'not ready: {marker}')
                    time.sleep(5)
                for rot in range(4):
                    sid=START[kind]+i
                    path_in=src/'games'/f'{sid}_{rot}.json.gz'
                    log=events(path_in)
                    assert log[0]['names'][(-rot)%4]=='pi0' and log[0]['seed'][0]==sid
                    ids.append(path_in.name)
                    acc.extend(encode(log,(-rot)%4,sid,rot,kind))
        packed(path,acc,sources=np.array(ids))
        n+=len(acc)
        print(time.ctime(),kind,lo,hi,len(acc),'labels',round(time.monotonic()-tic,1),'sec',flush=True)
    save(done,dict(kind=kind,lo=offset,hi=end,step=step,columns=['seed_or_source_index','rotation','event_index','seat','hand_start','turn','shanten','honba'],
                   cost='legal ron hand points before ura, deposits, honba, pao. Red fives separate. Full settlement in matches.'))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('kind')
    p.add_argument('end',type=int)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--step',type=int,default=12)
    p.add_argument('--wait',action='store_true')
    a=p.parse_args()
    process(a.kind,a.offset,a.end,a.step,a.wait)
