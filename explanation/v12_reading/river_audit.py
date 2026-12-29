"""Audit the fixed three human-test recommendations. Hand-only rescore, not a new policy."""
from hand_paths import *
import os, multiprocessing as mp
V=D/'river_audit'
OUT=V/'raw'
cfg=load(O/'config.json')
idx=load(ROOT/'explanation/runs/paper_3090/human_data/index.json')
checks=load(O/'sha256.json')
native=V/'libriichi.so'
base=np.r_[np.arange(34),4,13,22]
assert sha(native)==load(V/'build.json')['native']
spec=importlib.util.spec_from_file_location('libriichi',native)
lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib)
def replay(task):
    u,off,length=task;dest=OUT/('%05d.npz'%u)
    with (D/'test.tar').open('rb') as f:
        f.seek(off);blob=f.read(length)
    assert hashlib.sha256(blob).hexdigest()==idx[u]['sha256']
    raw=O/'raw'/dest.name;assert sha(raw)==checks[raw.name]
    with np.load(raw) as f:
        ids=f['id'];ok=~f['fallback'];ev=f['ev'];win=f['win'];legal=f['legal'];ann=f['announcement'];ch=f['choice'][:,:3];pay=f['pay']
    if not dest.exists():
        log=zstd.ZstdDecompressor().stream_reader(blob).read().splitlines()
        states=[lib.state.PlayerState(k) for k in range(4)]
        n=0;flips=0;seen=set();r=[]
        for j,line in enumerate(log):
            e=json.loads(line);k=e['type']
            if k=='start_kyoku':flips=1
            if n<len(ids) and ok[n] and n not in seen and ((k=='dahai' and ids[n,1]==j) or
                  (ann[n] and k in ('dora','reach_accepted') and all(json.loads(v)['type'] in ('dora','reach_accepted') for v in log[j:ids[n,1]]))):
                a=ids[n,2];s=states[a]
                assert bool(ann[n])==(j<ids[n,1])
                opp=[states[(a+t)%4] for t in (1,2,3)]
                held=np.sum([list(b.tehai) for b in opp],0)
                red=np.sum([b.akas_in_hand for b in opp],0);assert (red<=1).all()
                pub=s.river_sp([0]*34,[False]*3,False)
                hid=s.river_sp(held.tolist(),red.astype(bool).tolist(),False)
                assert pub[3]-hid[3]==held.sum() and hid[3]>=14-flips
                assert pub[2]==hid[2] and pub[4]==hid[4]
                r.append((n,held,red,pub[0],hid[0],pub[1],hid[1],list(pub[2]),pub[3],hid[3],pub[4],flips))
                seen.add(n)
            if k=='dora':flips+=1
            if n<len(ids) and ids[n,1]==j:
                assert k=='dahai' and ids[n,2]==e['actor'] and ids[n,0]==u
                if ok[n]:
                    assert n in seen
                    act=int(ids[n,2]);lst=np.flatnonzero(legal[n]).tolist()
                    assert all(np.array_equal(states[(act+k+1)%4].a_ron(act,lst),pay[n,k]) for k in range(3))
                n+=1
            for st in states:st.update(line.decode())
        assert n==len(ids) and len(r)==sum(ok)
        fields='row held red pub hid w0 wh searched n0 nh sh indicators'.split()
        val={k:np.array(v,dtype='f' if k in ('pub','hid','w0','wh') else ('i4' if k=='row' else 'i2')) for k,v in zip(fields,zip(*r))}
        val.update(id=ids[ok],choice=ch[ok],legal=legal[ok])
        tmp=dest.with_suffix('.part')
        with tmp.open('wb') as f:np.savez_compressed(f,**val)
        tmp.replace(dest)
    with np.load(dest) as z:
        assert np.array_equal(z['id'],ids[ok]) and np.array_equal(ch[ok],z['choice'])
        assert np.array_equal(legal[ok],z['legal']) and np.array_equal(z['row'],np.flatnonzero(ok))
        diff=np.abs(z['pub'][:,base]-ev[ok]);dw=np.abs(z['w0'][:,base]-win[ok])
        assert np.isfinite(z['hid']).all() and (z['hid']>=0).all()
        assert np.allclose(z['pub'][:,base],ev[ok],atol=.0005,rtol=2.e-5),(u,diff.max(),np.argmax(diff))
        assert dw.max()<1.e-5,(u,dw.max())
        return dict(uid=u,all=nrows(ids),points=int(ok.sum()),max_diff=float(diff.max()),max_dw=float(dw.max()),
                   all_zero=int((z['hid'].max(1)==0).sum()),sha256=sha(dest))
def nrows(ids):return len(ids)
def main():
    assert sha(D/'test.tar')==cfg['archive_sha'] and cfg['gamma']==1
    assert sha(ROOT/'explanation/runs/paper_3090/human_data/index.json')==cfg['input_index_sha']
    OUT.mkdir(exist_ok=True)
    with tarfile.open(D/'test.tar') as ar:
        loc={m.name[:-4]:(m.offset_data,m.size) for m in ar}
    tasks=[(u,*loc[idx[u]['sha256']]) for u in cfg['source_ids']]
    assert len(tasks)==len(set(cfg['source_ids']))==1030
    limit=int(sys.argv[1]) if len(sys.argv)>1 else 1030
    job='pilot' if limit<1030 else 'run'
    workers=min(limit,10)
    (V/(job+'_config.json')).write_text(json.dumps(dict(script=sha(Path(__file__)),extension=sha(native),source=sha(O/'config.json'),
        archive=cfg['archive_sha'],mask='nonfallback',workers=workers,count=limit,levels=cfg['order'][:3],mode='frozen recommendations, pre-reveal SP, held tiles removed from unseen pool; no future draws'),indent=2))
    start=time.time();items=[]
    with mp.get_context('fork').Pool(workers) as pool:
        for z in pool.imap_unordered(replay,tasks[:limit]):
            items.append(z)
            if len(items)%50==0 or len(items)==limit or len(items)==1:
                print(len(items),round(time.time()-start,2),sum(r['points'] for r in items),flush=True)
    summary={k:sum(r[k] for r in items) for k in ['all','points','all_zero']}
    summary.update(games=len(set(r['uid'] for r in items)),max_diff=max(r['max_diff'] for r in items),max_dw=max(r['max_dw'] for r in items))
    print(summary)
    if job=='run':
        assert summary['games']==len(list(OUT.glob('*.npz')))==1030 and summary['all']==490363 and summary['points']==437899
    (V/(job+'_verified.json')).write_text(json.dumps(dict(summary=summary,files=sorted(items,key=lambda z:z['uid'])),indent=2))
if __name__=='__main__':main()
