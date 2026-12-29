"""How much does one play-out tell? Written after the main result, saved data only. python fork_noise.py

Trials use the opponents' real hands, so their gains are upper bounds for a player who cannot see them.
"""
import numpy as np, itertools
from pathlib import Path
z=[np.load(p) for p in sorted((Path(__file__).resolve().parents[1] / 'runs/v13_ladder/fork').glob('[0-9]*.npz'))]
R=np.concatenate([a['rows'] for a in z]);S=np.concatenate([a['score'] for a in z])
c={k:j for j,k in enumerate(z[0]['cols'])};seat=R[:,c['seat']].astype(int)
m=np.take_along_axis(S,seat[:,None,None,None,None],4)[...,0].astype(float)
w=R[:,c['differing']]/np.minimum(R[:,c['differing']],8)
tie=(abs(R[:,c['d_ev']])<10)&(abs(R[:,c['d_risk']])<20)
_,wall=np.unique(R[:,c['wall']],return_inverse=True);W=wall.max()+1
B=np.stack([np.bincount(np.random.default_rng(i).integers(0,W,W),minlength=W) for i in range(1000)])
def mean(v,k):
    a,b=np.bincount(wall,np.where(k,v,0)*w,W),np.bincount(wall,k*w,W);return [round(a.sum()/b.sum(),1),*np.percentile((B@a)/(B@b),[2.5,97.5]).round(1)]
for tag,k in dict(all=np.ones(len(R),bool),tie=tie).items():
    for ci,cn in enumerate(('black goes on','rule goes on')):
        d=m[:,:,0,ci]-m[:,:,1,ci]                       # n, walls
        within=np.average(d[k].var(1,ddof=1),weights=w[k]); tot=np.cov(d[k].mean(1),aweights=w[k]); true=tot-within/4
        mu=np.average(d[k].mean(1),weights=w[k])
        print(tag,cn,'mean %.1f'%mu,'one-wall SD %.0f'%within**.5,'true SD between positions %.0f'%max(true,0)**.5,'walls for 1.96 se = mean: %.0f'%(1.96**2*within/mu**2), 'black better/equal/worse on one wall', [round(float(np.average(x[k].mean(1),weights=w[k])),3) for x in (d>0,d==0,d<0)])
        # choose by trying s walls, score on the walls left out; gain over the rule's tile
        for s in (1,2,3):
            g=[]
            for tr in itertools.combinations(range(4),s):
                te=[x for x in range(4) if x not in tr]
                g.append(np.where(d[:,tr].mean(1)>0,1,0)*d[:,te].mean(1))
            print('   try',s,'walls: gain over rule tile',mean(np.mean(g,0),k),' always black',mean(d.mean(1),k))
