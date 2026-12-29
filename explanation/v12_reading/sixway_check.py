"""Verify a balanced six-policy field, then compute the requested tournament ranking.
All rotations of one shuffle are kept together; stratify by lineup and relative order.
No opponents, weights or tuning settings are selected using these data.
"""
import collections, hashlib, json, itertools, math, sys
from pathlib import Path
import numpy as np
def read(p):return json.loads(p.read_bytes())
def inspect(folder,finish):
    workers=[read(p) for p in sorted(folder.glob('worker-*.json'))]
    cfg=workers[0]['config']
    assert all(v['config']==cfg for v in workers)
    sha=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    ids=cfg['names']; assert len(set(ids))==6
    groups=list(itertools.combinations(range(6),4))
    orders=list(itertools.permutations(range(1,4)))
    results={}
    rounds=set()
    seen=collections.Counter()
    for path in sorted((folder/'raw').glob('*.json')):
        pack=read(path)
        assert pack['fingerprint']==sha
        first=pack['start']
        assert first==int(path.stem)
        assert all(len(pack[k])==60*pack['rounds'] for k in ['wall','seats','results'])
        for j in range(pack['rounds']):
            r=first+j
            assert r not in rounds
            rounds.add(r)
            for i,g in enumerate(groups):
                v=np.zeros((6,7))
                order=orders[(r+i)%6]
                players=[g[0]]+[g[c] for c in order]
                expected=cfg['origin']+r*15+i
                assert expected not in results
                for k in range(4):
                    ix=j*60+4*i+k
                    s=pack['seats'][ix]
                    assert s==players[k:]+players[:k] and pack['wall'][ix]==expected
                    seen[tuple(s)]+=1
                    score,rank,hands,draws,stats=pack['results'][ix]
                    assert sum(score)==100000 and hands>0 and 0<=draws<=hands
                    assert sorted(rank)==list(range(4))
                    assert sorted(range(4),key=rank.__getitem__)==sorted(range(4),key=lambda z:(-score[z],z))
                    assert sum(st[2] for st in stats)==sum(st[4] for st in stats)
                    for seat,role in enumerate(s):
                        st=stats[seat]; assert len(st)==14 and st[0]==st[1]+st[2]
                        v[role]+=[rank[seat]+1,1,hands,st[0],st[4],rank[seat]==0,rank[seat]==3]
                results[expected]=v
    print('verified',len(rounds),'rounds',len(results),'walls',len(results)*4,'matches')
    if not finish:return
    size=max(w['stop'] for w in workers)
    assert rounds==set(range(size)) and size%6==0
    assert len(seen)==360 and set(seen.values())=={size//6}
    z=np.stack([results[s] for s in sorted(results)]).reshape(-1,90,6,7)
    total=z.sum((0,1))
    assert np.all(total[:,1]==40*size)
    intervals={};ranking=[]
    rng=np.random.default_rng(20261221)
    out=[]
    for _ in range(100):
        sub=rng.integers(len(z),size=(100,len(z),90))
        x=z[:,:,:,0][sub,np.arange(90)].sum((1,2))/total[:,1]
        out.append(x)
    bs=np.concatenate(out)
    avg=total[:,0]/total[:,1]
    for j in np.argsort(avg):
        t=total[j]
        ranking.append(dict(model=ids[j],matches=int(t[1]),placement=float(avg[j]),
                    interval=np.quantile(bs[:,j],[.025,.975]).tolist(),wins=float(t[3]/t[2]),
                    dealin_events_per_hand=float(t[4]/t[2]),first=float(t[5]/t[1]),fourth=float(t[6]/t[1])))
    for j in [0,2,3,4,5]:
        intervals[ids[j]]=dict(gain=float(avg[j]-avg[1]),interval=np.quantile(bs[:,j]-bs[:,1],[.025,.975]).tolist())
    report=dict(matches=4*len(results),shuffles=len(results),lineups=15,appearances_per_pair=24*size,
        repeats_per_order=size//6,ranking=ranking,L1_placement_gain_against_field_means=intervals,
        method='Mean rank, 1 best. Marginal 95% intervals from 10000 bootstrap resamples of wall blocks within each of 90 lineup/order strata. Same shuffle in four rotations. Positive gain favors L1.',
        fingerprint=sha)
    print(json.dumps(report,indent=2))
    (folder/'standings.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    inspect(Path(sys.argv[1]),'--final' in sys.argv)
