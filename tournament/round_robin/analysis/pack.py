import json,os,tarfile,sys,numpy as np
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent)); import schedule as S
sys.stdout.reconfigure(encoding='utf-8')
R=Path(os.getenv('ELO_OUT', ROOT/'runs/round_robin'))
B={}; t=tarfile.open(R/'d_elo_raw.tar.xz','r|xz')
for m in t:
    n=m.name.split('/')[-1]
    if m.name.startswith('raw/') and n[0].isdigit() and n.endswith('.json'):
        d=json.loads(t.extractfile(m).read()); b=(d['seeds'][0][0]-S.ORIGIN)//S.WALLS
        s,w=S.batch(b)
        assert d['seats']==s and [tuple(x) for x in d['seeds']]==w and b not in B,(m.name,b)
        r=d['responses']; assert len(r)==len(s)
        B[b]=(np.array(s,'i1'),np.array([x[0] for x in r],'i4'),np.array([x[1] for x in r],'i1'),np.array([[x[2],x[3]] for x in r],'i2'),np.array([x[4] for x in r],'i4'))
    elif n=='config.json': cfg=json.loads(t.extractfile(m).read())
assert sorted(B)==list(range(S.BATCHES)) and cfg['names']==S.NAMES
seats,score,rank,rounds,stats=[np.concatenate([B[b][i] for b in range(S.BATCHES)]) for i in range(5)]
tot=score.sum(1); assert (np.sort(rank,1)==np.arange(4)).all() and (tot<=100000).all()
# rank must agree with score order (ties broken by seat)
o=np.take_along_axis(score,np.argsort(rank,1),1); assert (np.diff(o,axis=1)<=0).all()
g=np.bincount(seats.ravel()); assert len(set(g))==1
print('games',len(seats),'per model',g[0],'total!=100000:',(tot!=100000).sum(),'rounds',rounds[:,0].min(),rounds[:,0].mean(),rounds[:,0].max())
lost=100000-tot; print('leftover sticks',Counter(lost.tolist()).most_common(6))
print('identical rotations check: distinct score rows',len(np.unique(score,axis=0)))
np.savez(R/'games.npz',seats=seats,score=score,rank=rank,rounds=rounds,stats=stats); print('saved')
