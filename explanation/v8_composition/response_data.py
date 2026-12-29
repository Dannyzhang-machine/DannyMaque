"""Re-evaluate frozen programs on legacy program-game discards.
One nice CPU thread. No game generation, primary archives or humans' records.
"""
from settings8 import HERE,NODE,conf,sha,os,json,sys
from layout8 import OPP
from pathlib import Path
import gzip,time,tempfile,fcntl,datetime as dt
import hashlib
import numpy as np

SOURCES=[('v3_rules/results/E7/A_self/games',('self',),1,125),
         ('v3_rules/results/E7/B_s42/games',('s42',),4,63),
         ('runs/paper_3090/dual_games',('clones_vs_ai','top_mix'),4,120),
         ('runs/paper_4080/pool_games',('holdout_a',),4,320)]
W=HERE/'responses'
BATCH=128
def init():
    assert NODE==25
    conf(1)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import arena as backend
    backend.torch.set_num_threads(1)
    backend.torch.set_num_interop_threads(1)
    assert not backend.torch.cuda.is_available()
    pilot=json.loads((HERE/'pilot25_0.json').read_text())
    assert sha(backend.libriichi.__file__)==pilot['simulator']
    assert sha(sys.modules['mjselfplay.evaluate'].__file__)==pilot['engine']
    eng=[]
    for name in OPP:
        assert sha(backend.specs[name].split(':',1)[1])==pilot['weights'][name]
        e=backend.make_engine(backend.specs[name],backend.torch.device('cpu'),name)
        assert e.version==4 and not e.amp and e.temperature==e.epsilon==0
        assert not e.enable_rule_based_agari_guard
        eng.append(e)
    return backend.libriichi,eng

def schedule():
    jobs=[]
    for k,(src,tabs,rot,n) in enumerate(SOURCES):
        folder=HERE.parent/src
        d=json.loads((folder/'manifest.json').read_text())
        assert n==d['seeds']
        for s in range(d['start'],d['start']+n):
            paths=[folder/f'{s}_{tab}_{i}.json.gz' for tab in tabs for i in range(rot)]
            assert all(p.is_file() for p in paths)
            jobs.append((k,s,paths))
    assert len(set(j[1] for j in jobs))==len(jobs)==628 and sum(len(j[2]) for j in jobs)==2617
    return jobs

def play(game,lib,eng,batch=BATCH):
    # [hand id, discarder, 3 legal bitmasks, 3*4 focal responses]
    # Bits 0..5 and action codes 38..43 represent low/middle/high chi, pon,
    # open kan and ron. Pass = action code 45. No appeal to action labels from the log.
    rec=[]
    handles=[]
    observations=[]
    masks=[]
    def flush():
        if not handles:return
        n=len(handles)
        x=np.stack(observations)
        m=np.stack(masks)
        for i,e in enumerate(eng):
            actions=np.asarray(e.react_batch(x,m,None)[0])
            assert actions.shape==(n,) and m[np.arange(n),actions].all()
            for (row,j),v in zip(handles,actions):
                rec[row][5+4*j+i]=int(v)
        observations.clear();masks.clear();handles.clear()
    hand=-1
    states=None
    with gzip.open(game,'rt',encoding='utf-8') as fp:
        for line in fp:
            if not line.strip():continue
            ev=json.loads(line)
            kind=ev['type']
            if kind=='start_kyoku':
                states=[lib.state.PlayerState(i) for i in range(4)]
                hand+=1
            if not states:continue
            if kind in ['end_kyoku','end_game']:
                states=None
                continue
            candidates=[st.update(line) for st in states]
            if kind!='dahai':continue
            actor=int(ev['actor'])
            rec.append([hand,actor]+[0]*3+[45]*12)
            for j in range(3):
                ix=(actor+1+j)%4
                c=candidates[ix]
                if not c.can_act:continue
                assert c.can_pass and not c.can_discard
                legal=[c.can_chi_low,c.can_chi_mid,c.can_chi_high,c.can_pon,c.can_daiminkan,c.can_ron_agari]
                assert any(legal) and (j==0 or not any(legal[:3]))
                obs,mask=states[ix].encode_obs(4,False)
                m=np.asarray(mask,dtype=bool)
                assert m.shape==(46,) and m[45] and not m[44] and not m[:38].any()
                assert m[38:44].tolist()==legal
                rec[-1][2+j]=sum(int(v)<<b for b,v in enumerate(legal))
                handles.append((len(rec)-1,j))
                observations.append(np.asarray(obs,dtype=np.float32))
                masks.append(m)
                if len(handles)==batch:flush()
    flush()
    assert hand+1<256 and len(rec)>0 and hand==rec[-1][0]
    z=np.asarray(rec,dtype=np.uint8)
    assert np.all(((z[:,2:5]&24)>0).sum(1)<=1)
    assert np.all(((z[:,3:5]&7)>0).sum(1)==0)
    return z

def main(small):
    started=time.time()
    jobs=schedule()
    lib,eng=init()
    if small:
        path=jobs[0][2][0]
        x=play(path,lib,eng)
        y=play(path,lib,eng)
        np.testing.assert_array_equal(x,y)
        print('pilot same-batch equality',path.name,len(x),np.count_nonzero(x[:,2:5]),
              hashlib.sha256(x.tobytes()).hexdigest(),time.time()-started)
        return
    W.mkdir(exist_ok=True)
    lock=(W/'cpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cap=dt.datetime(2026,12,18,1,30,tzinfo=dt.timezone.utc).timestamp()
    archive=sha(HERE/'response_plan.md')
    source=sha(HERE/'response_data.py')
    # Balanced traversal across sources. The data files stay indexed in original order.
    order=sorted(range(len(jobs)),key=lambda i:
        ((jobs[i][1]%(10**6))/SOURCES[jobs[i][0]][3],jobs[i][0]))
    count=0
    for ix in order:
        k,s,paths=jobs[ix]
        p=W/f'{s}.npz'
        if p.exists():continue
        if (W/'stop').exists() or time.time()>cap:break
        t=time.time()
        data=[play(path,lib,eng) for path in paths]
        counts=list(map(len,data))
        with tempfile.NamedTemporaryFile(dir=W,delete=False) as fp:
            np.savez_compressed(fp,records=np.concatenate(data,axis=0),lengths=counts,
                hashes=[sha(p) for p in paths],group=k,seed=s,plan=archive,source=source)
        os.replace(fp.name,p)
        count+=1
        print(int(time.time()),k,s,len(paths),count,round(time.time()-t,2),flush=True)
    print('end',count,round(time.time()-started))

if __name__=='__main__':main('--pilot' in sys.argv)
