"""Check all independent old-game response probes and release a compact CPU archive."""
from response_data import W,schedule,HERE,sha,OPP,np,json,os
import gzip
from collections import Counter

def check_discards(path,rows):
    # A hand may end before its first discard. Check the actual log so that
    # an omitted hand cannot silently be mistaken for an abortive draw.
    hands=[]
    discards=[]
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            if not line.strip(): continue
            ev=json.loads(line)
            if ev['type']=='start_kyoku':hands.append([])
            if hands:hands[-1].append(ev['type'])
            if ev['type']=='dahai':discards.append([len(hands)-1,int(ev['actor'])])
    np.testing.assert_array_equal(np.asarray(discards),rows[:,:2])
    assert len(hands)==int(rows[-1,0])+1
    return [','.join(hand[:4]) for hand in hands if 'dahai' not in hand]

def main():
    jobs=schedule()
    data=[]
    sizes=[]
    ids=[]
    provenance=[]
    lengths=set()
    blank=Counter()
    assert len(list(W.glob('*.npz')))==len(jobs)
    for k,s,files in jobs:
        with np.load(W/f'{s}.npz',allow_pickle=False) as z:
            assert s==int(z['seed']) and k==int(z['group'])
            assert sha(HERE/'response_plan.md')==str(z['plan'])
            assert sha(HERE/'response_data.py')==str(z['source'])
            assert z['hashes'].tolist()==[sha(p) for p in files]
            provenance.extend(z['hashes'].tolist())
            x=z['records']
            n=z['lengths'].tolist()
            assert len(n)==len(files)
            assert x.shape==(sum(n),17) and x.dtype==np.uint8
            for path,a in zip(files,np.split(x,np.cumsum(n)[:-1])):
                assert (a[:,1]<4).all()
                blank.update(check_discards(path,a))
                lengths.add(len(a))
            data.append(x)
            sizes+=n
            ids.extend([(k,s,i) for i in range(len(files))])
    tag=HERE/'responses.npz'
    np.savez_compressed(tag,records=np.concatenate(data),lengths=sizes,
        ids=np.array(ids,dtype=np.int64),hashes=provenance,policies=OPP)
    meta=dict(sha256=sha(tag),records=sum(sizes),games=len(sizes),seeds=len(jobs),hands_without_discards=dict(blank),
          first_source=sha(HERE/'response_data.py'),plan=sha(HERE/'response_plan.md'),
          identity=sha(HERE/'response_identity.md'),programs=OPP,
          source_games=[sum(k==i for k,s,v in ids) for i in range(4)])
    (HERE/'response_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('verified',meta)
if __name__=='__main__':main()
