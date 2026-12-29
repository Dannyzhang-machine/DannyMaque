"""A1 discussion. Human decisions without model scores. Definitions use only
the player's hand, the declaring opponent's river and subsequent discards."""
from hand_paths import *
def run():
    c=load(O/'config.json')
    src=ROOT/'explanation/runs/paper_3090/human_data/index.json';idx=load(src)
    native=P/'native/libriichi.so'
    assert sha(D/'test.tar')==c['archive_sha'] and sha(src)==c['input_index_sha'] and sha(native)==c['native_sha']
    spec=importlib.util.spec_from_file_location('libriichi',native)
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib)
    tiles=c['tiles'];base=np.r_[np.arange(34),4,13,22]
    records=[];counts=Counter()
    with tarfile.open(D/'test.tar') as ar:
        for g,u in enumerate(c['source_ids']):
            block=idx[u]['sha256']
            blob=ar.extractfile(block+'.zst').read()
            assert hashlib.sha256(blob).hexdigest()==block
            lines=zstd.ZstdDecompressor().stream_reader(blob).read().splitlines()
            states=[lib.state.PlayerState(s) for s in range(4)]
            for j,line in enumerate(lines):
                e=json.loads(line);k=e['type'];a=e.get('actor')
                if k=='start_kyoku':
                    origin=j;safe=[set() for _ in range(4)];decl=[];pending=None
                if k=='reach_accepted':decl.append(a)
                if k in ('reach','dora') and len(decl)==1:
                    for b,s in enumerate(states):
                        if s.last_cans.can_discard and b not in decl and pending is None:
                            pending=(b,s.encode_obs(4,False),s.shanten)
                keep=None
                if k=='dahai':
                    counts['dahai']+=1
                    tid=tiles.index(e['pai'])
                    if len(decl)==1 and a not in decl:
                        st=states[a];opp=decl[0]
                        if pending is not None:
                            b,(obs,mask),sh=pending;assert b==a
                        else:
                            obs,mask=st.encode_obs(4,False);sh=st.shanten
                        assert mask[tid]
                        z=np.unique(base[mask[:37]])
                        assert set(z)==set(np.flatnonzero(obs[874]))
                        safe_ids=set(z)&safe[opp]
                        assert not any(states[opp].a_ron(a,[i for i in np.flatnonzero(mask[:37]) if base[i] in safe_ids]))
                        if sh==0:keep=set(np.flatnonzero((obs[875]+obs[876])>0))&set(z)
                        elif sh==1:keep=set(np.flatnonzero(obs[876]))&set(z)
                        else:keep=set()
                        if safe_ids and set(z)-safe_ids:
                            records.append([g,origin,a,j,opp,bool(keep),bool(keep&safe_ids),bool(keep-safe_ids),
                                 base[tid] in safe_ids,base[tid] in keep,st.self_riichi_declared])
                    pending=None
                    safe[a].add(base[tid])
                    for b in decl:safe[b].add(base[tid])
                raw=line.decode()
                for st in states:st.update(raw)
                if keep is not None:
                    counts['checked']+=1
                    assert (states[a].shanten==0)==(base[tid] in keep),(g,j,sh,tid)
            if g%200==0:print(g,len(records),flush=True)
    assert counts['dahai']==524766
    print(counts)
    x=np.array(records)
    g,h,a,j,b,can,both,other,s,t,r=x.T
    rng=np.random.default_rng(42)
    W=rng.multinomial(1030,np.full(1030,1/1030),size=2000)
    for label,m in [('all',g>=0),('no_declaration',r==0)]:
        for ty,flag in [('options',m),('compatible',m&(both==1)&(other==1)),('conflict',m&(can==1)&(both==0))]:
            print(label,ty,flag.sum(),'games',len(np.unique(g[flag])),'safe',s[flag].sum(),'ten',t[flag].sum(),'both',(s[flag]*t[flag]).sum(),'neither',((1-s[flag])*(1-t[flag])).sum(),flush=True)
            if ty=='conflict':
                for y in [t,s]:
                    z=(W@np.bincount(g[flag],weights=y[flag],minlength=1030))/(W@np.bincount(g[flag],minlength=1030))
                    print(y[flag].mean(),np.quantile(z,[.025,.975]))
    np.save(A/'human_safe_tenpai.npy',x)
if __name__=='__main__':run()
