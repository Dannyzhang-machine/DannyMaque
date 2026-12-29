"""Single-step choice among every immediate legal discard after a draw.
Discard options with at most one possible responder have exactly zero TV for
either comparison. Screened and unscreened traversals are compared on a pilot.
"""
from response_data import HERE,W,sha,init,schedule,BATCH,os,json,sys,time,tempfile,fcntl,dt,gzip,np
from pathlib import Path
import hashlib
ROOT=HERE/'discard'
TILES=[f"{n}{s}" for s in "mps" for n in range(1,10)]+list("ESWNPFC")+["5mr","5pr","5sr"]
BASE=[*range(34),4,13,22]
MAXTIME=dt.datetime(2026,12,18,8,40,tzinfo=dt.timezone.utc).timestamp()

def prescreen(st,actor):
    # Safe supersets of call opportunities, never a learned filter.
    rows=[st[(actor+j)%4] for j in range(1,4)]
    hands=[s.tehai for s in rows]
    waits=[s.waits for s in rows]
    def chi(t):
        if t>=27:return False
        a=hands[0]; r=t%9
        return ((r<=6 and a[t+1] and a[t+2]) or (1<=r<=7 and a[t-1] and a[t+1])
                or (r>=2 and a[t-1] and a[t-2]))
    def test(t):
        left=waits[0][t] or hands[0][t]>=2 or bool(chi(t))
        across=waits[1][t] or hands[1][t]>=2
        right=waits[2][t] or hands[2][t]>=2
        return left+across+right>=2
    return test

def replies(prefix,discard,actor,lib):
    line=json.dumps(discard,separators=(',',':'))
    choices=[]
    flags=[0]*3
    for j in range(3):
        seat=(actor+j+1)%4
        w=lib.state.PlayerState(seat)
        for text in prefix:w.update(text)
        c=w.update(line)
        if not c.can_act:continue
        assert c.can_pass
        legal=[c.can_chi_low,c.can_chi_mid,c.can_chi_high,c.can_pon,c.can_daiminkan,c.can_ron_agari]
        assert any(legal) and (not any(legal[:3]) or j==0)
        flags[j]=sum(int(t)<<b for b,t in enumerate(legal))
        choices.append((j,w,legal))
    return flags,choices

def process(path,lib,eng,screen=True):
    states=None
    hand=-1
    seen=0
    decisions=[]
    events=[]
    calls=[];observations=[];masks=[]
    def flush():
        if not calls:return
        x=np.stack(observations)
        m=np.stack(masks)
        for k,e in enumerate(eng):
            val=np.asarray(e.react_batch(x,m,None)[0])
            assert m[np.arange(len(calls)),val].all()
            for (row,who),action in zip(calls,val):
                events[row][5+4*who+k]=int(action)
        calls.clear();observations.clear();masks.clear()
    with gzip.open(path,'rt',encoding='utf-8') as fp:
        lines=[line for line in fp if line.strip()]
    evs=list(map(json.loads,lines))
    for idx,(ev,line) in enumerate(zip(evs,lines)):
        kind=ev['type']
        if kind=='dahai':seen+=1
        if kind=='start_kyoku':
            states=[lib.state.PlayerState(seat) for seat in range(4)]
            prefix=[]
            hand+=1
        if not states:continue
        if kind in ['end_kyoku','end_game']:
            states=None
            continue
        prefix.append(line)
        actions=[s.update(line) for s in states]
        if kind!='tsumo':continue
        actor=int(ev['actor'])
        focal=states[actor]
        assert focal.last_self_tsumo()==ev['pai']
        if not actions[actor].can_discard or focal.self_riichi_accepted:continue
        _,mask=focal.encode_obs(4,False)
        choices=np.flatnonzero(np.asarray(mask,dtype=bool)[:37])
        if len(choices)<2:continue
        test=prescreen(states,actor)
        current=len(decisions)
        decisions.append([hand,actor,len(choices),0,0,-1])
        nex=evs[idx+1]
        if nex['type']=='dahai' and nex['actor']==actor:
            assert TILES.index(nex['pai']) in choices
        for t in choices:
            tile=TILES[t]
            draw=(tile==ev['pai'])
            original=(nex.get('type')=='dahai' and nex.get('actor')==actor and
                    nex.get('pai')==tile and nex.get('tsumogiri')==draw)
            if original:decisions[-1][-1]=seen
            possible=test(BASE[t])
            decisions[-1][3]+=int(possible)
            if screen and not possible:continue
            event=dict(type='dahai',actor=actor,pai=tile,tsumogiri=draw)
            flags,sts=replies(prefix,event,actor,lib)
            if len(sts)<2:continue
            assert possible
            decisions[-1][4]+=1
            events.append([current,seen if original else -1]+flags+[45]*12)
            for j,w,legal in sts:
                obs,m=w.encode_obs(4,False)
                m=np.asarray(m,dtype=bool)
                assert not m[:38].any() and not m[44] and m[45] and m[38:44].tolist()==legal
                calls.append((len(events)-1,j))
                observations.append(np.asarray(obs,dtype=np.float32))
                masks.append(m)
                if len(calls)==BATCH:flush()
    flush()
    a=np.asarray(decisions,dtype=np.int16)
    b=np.asarray(events,dtype=np.int16).reshape(-1,17)
    assert a.shape[1]==6 and a[:,4].sum()==len(b) and np.all(a[:,4]<=a[:,3])
    return a,b

def validate(a,b,original):
    idx=b[:,1]>=0
    same=original[b[idx,1]]
    np.testing.assert_array_equal(same[:,:2],a[b[idx,0],:2])
    np.testing.assert_array_equal(same[:,2:5],b[idx,2:5])
    actual=a[:,5]
    needed=np.flatnonzero((actual>=0) & (((original[actual,2:5]!=0).sum(1))>=2))
    np.testing.assert_array_equal(b[idx,0],needed)
    # A batch size can affect a numerical tie, count any discrepancies.
    return int(idx.sum()),int(np.count_nonzero(same[:,5:]!=b[idx,5:]))

def main():
    jobs=schedule()
    lib,eng=init()
    if '--pilot' in sys.argv:
        k,s,files=jobs[0]
        with np.load(W/f'{s}.npz') as src:
            aligned=src['records'][:src['lengths'][0]]
        start=time.time()
        a,b=process(files[0],lib,eng)
        compared=validate(a,b,aligned)
        print('time',time.time()-start,'decisions',len(a),'candidates',a[:,2:5].sum(0),'old checks',compared,flush=True)
        start=time.time()
        x,y=process(files[0],lib,eng,False)
        np.testing.assert_array_equal(a,x)
        np.testing.assert_array_equal(b,y)
        print('full sweep matches',time.time()-start,flush=True)
        return
    ROOT.mkdir(exist_ok=True)
    protocol=sha(HERE/'discard_plan.md')
    code=sha(HERE/'discard_options.py')
    # Interleave sources evenly. Separate workers may take unclaimed seeds.
    order=sorted(range(len(jobs)),key=lambda i:
        ((jobs[i][1]%10**6)/[125,63,120,320][jobs[i][0]],jobs[i][0]))
    n=0
    for j in order:
        if time.time()>MAXTIME or (ROOT/'stop').exists():break
        k,s,files=jobs[j]
        out=ROOT/f'{s}.npz'
        if out.exists():continue
        with out.with_suffix('.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if out.exists():continue
            t=time.time()
            with np.load(W/f'{s}.npz',allow_pickle=False) as old:
                assert old['hashes'].tolist()==[sha(f) for f in files]
                prior=np.split(old['records'],np.cumsum(old['lengths'])[:-1])
            results=[process(f,lib,eng) for f in files]
            checks=[validate(a,b,v) for (a,b),v in zip(results,prior)]
            counts=[[len(a),len(b)] for a,b in results]
            A=np.vstack([a for a,b in results])
            B=np.vstack([b for a,b in results])
            with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as fp:
                np.savez_compressed(fp,candidates=A,queries=B,counts=counts,verified=checks,seed=s,source=k,
                       code=code,protocol=protocol,original=sha(W/f'{s}.npz'),start=t,stop=time.time())
            os.replace(fp.name,out)
            n+=1
            print(int(time.time()),k,s,n,len(files),round(time.time()-t,2),flush=True)
    print('finished',n,flush=True)
if __name__=='__main__':main()
