"""Read-only extraction on the original host. Store anonymous rotated ranks only."""
import json
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent
exp=out.parent
lines=json.loads((exp/'v5_h_overnight/lineups.json').read_text())['lineups']
rot=(np.arange(4)[None,:]-np.arange(4)[:,None])%4
def validate(r,score):
    assert r.shape==score.shape==(25,4,4)
    assert (np.sort(r,2)==np.arange(4)).all() and (score.sum(2)==100000).all()
    assert (np.diff(np.take_along_axis(score,np.argsort(r,axis=2),axis=2),axis=2)<=0).all()

mixed=[]
for i,players in enumerate(lines):
    blocks=[]
    for beg in range(0,600,25):
        main='v4_final/results/F2' if beg<300 else 'v5_h_overnight/results/H4_f2_ext'
        with np.load(exp/main/'parts'/f'L{i:02}'/f'{beg:04}.npz') as b:
            assert b['lineup'].tolist()==players and (b['order']==rot).all()
            assert (b['seeds']==2026112900+beg+np.arange(25)).all()
            validate(b['ranks'], b['scores'])
            blocks.append(b['ranks'])
    mixed.append(np.concatenate(blocks))
extras=[]
extra_lines=[]
with np.load(exp/'v6_transfer/node25.npz') as d:
    ids={n:i for i,n in enumerate(d['tags'])}
    ranks,scores=d['ranks'],d['scores']
    for i,line in enumerate(lines):
        if len(set(line)&{'it240','rl_v1'})!=1:continue
        extra_lines.append([{'it240':'rl_v1','rl_v1':'it240'}.get(n,n) for n in line])
        parts=[ids[f'mixed/L{i:02}/{k:04}'] for k in range(0,600,25)]
        for idx in parts: validate(ranks[idx],scores[idx])
        extras.append(np.concatenate(ranks[parts]))
# Change from absolute seat to policy index within each lineup.
ordered=np.take_along_axis(np.stack(mixed+extras),np.argsort(rot,axis=1)[None,None,:,:],axis=-1)
assert ordered.shape==(67,600,4,4)
np.savez_compressed(out/'lineups.npz',lineups=lines+extra_lines,ranks=ordered.astype('i1'))
print(ordered.shape, '48 original and 19 paired replacements')
