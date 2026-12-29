"""Replay original Tenhou hands. Link each pre-discard snapshot to the frozen reader outputs."""
import hashlib, json, tarfile, sys, importlib.util, time
from pathlib import Path
import numpy as np
import zstandard as zstd
from collections import Counter

ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'explanation/runs/a_20261221'
D=P/'human_eval_v1'
O=D/'offline'
A=D/'paths_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def run(limit):
    A.mkdir(exist_ok=True)
    c=load(O/'config.json')
    src=ROOT/'explanation/runs/paper_3090/human_data/index.json'
    native=P/'native/libriichi.so'
    assert sha(D/'test.tar')==c['archive_sha'] and sha(src)==c['input_index_sha'] and sha(native)==c['native_sha']
    idx=load(src)
    checks=load(O/'sha256.json')
    spec=importlib.util.spec_from_file_location('libriichi',native)
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib)
    tiles=[str(i)+s for s in 'mps' for i in range(1,10)]+list('ESWNPFC')+['5mr','5pr','5sr']
    st=time.time()
    totals=Counter()
    rows=[]; views=[]
    with tarfile.open(D/'test.tar') as ar:
        assert len(ar.getmembers())==len(set(c['source_ids']))==1030
        for g,u in enumerate(c['source_ids'][:limit]):
            p=O/'raw'/('%05d.npz'%u)
            assert sha(p)==checks[p.name]
            block=idx[u]['sha256']
            blob=ar.extractfile(block+'.zst').read()
            assert hashlib.sha256(blob).hexdigest()==block and idx[u]['split']=='test'
            lines=zstd.ZstdDecompressor().stream_reader(blob).read().splitlines()
            with np.load(p) as f:
                ids=f['id'];pay=f['pay'];ready=f['waits'];legal=f['legal'];ri=f['riichi']
            states=[lib.state.PlayerState(s) for s in range(4)]
            n=0; nb=0
            for j,line in enumerate(lines):
                e=json.loads(line);k=e['type'];a=e.get('actor')
                if k=='start_kyoku':
                    totals['hands']+=1
                    origin=j
                    last=[-1]*4; calls=[0]*4;reach=[0]*4;decl=[0]*4
                    since=[0]*4; prev=[()]*4; start=[-1]*4
                if k=='reach':decl[a]=1
                if k=='reach_accepted':reach[a]=1
                if k in ('pon','chi','daiminkan'):calls[a]+=1
                if k=='dahai':
                    nb+=1
                    if n<len(ids) and j==ids[n,1]:
                        assert ids[n,0]==u and ids[n,2]==a and ids[n,3]==origin and ids[n,9]==tiles.index(e['pai'])
                        others=[(a+t)%4 for t in (1,2,3)]
                        cand=np.where(legal[n])[0].tolist()
                        for h,b in enumerate(others):
                            s=states[b]
                            assert np.array_equal(s.waits,ready[n,h]) and reach[b]==ri[n,h]
                            assert np.array_equal(s.a_ron(a,cand),pay[n,h])
                            views.append((g,origin,j,a,b,last[b],calls[b],reach[b],since[b],start[b],s.shanten))
                        n+=1
                raw=line.decode()
                for s in states:s.update(raw)
                if k=='dahai':
                    s=states[a]
                    w=tuple(i for i,v in enumerate(s.waits) if v)
                    if w and not prev[a]:start[a]=j
                    if not w:start[a]=-1
                    same=bool(prev[a]) and w==prev[a]
                    since[a]=since[a]+1 if e['tsumogiri'] and not decl[a] else 0
                    rows.append((g,origin,j,a,s.at_turn,calls[a],decl[a],reach[a],int(e['tsumogiri']),
                                 s.shanten,len(w),int(same),start[a],int(bool(prev[a]))))
                    last[a]=j;prev[a]=w
            assert n==len(ids)
            totals['decisions']+=n;totals['discards']+=nb;totals['games']+=1
            if g%100==0:print(totals,round(time.time()-st,2),flush=True)
    print(totals,round(time.time()-st,2),flush=True)
    if not limit:
        assert (totals['discards'],totals['decisions'])==(524766,490363)
        np.savez(A/'events.npz',turns=np.asarray(rows,'i4'),views=np.asarray(views,'i4').reshape(-1,3,11))
        (A/'matched.json').write_text(json.dumps(dict(totals,archive=sha(D/'test.tar'),script=sha(Path(__file__))),indent=2))
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else None)
