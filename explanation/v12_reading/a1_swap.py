"""Paired offline decision diagnostics, no training or game simulation.

For each opponent factor P(ron on a) into its mean across the current
legal discard IDs and a mean-one relative profile. Recombine those
factors and the conditional point forecasts independently. Check all
hybrid probabilities, and reproduce archived actions at both endpoints.
"""
from a1_decisions import np,d,averages,pairs,add,LEVELS
from a1_information import write
from a1_within import starts,groups
from itertools import product
import math

def hybrid(block,safe=False):
    a,b,c=block
    if a==b:
        p=d.rp[:,:,a]
    else:
        # k is common, so the ratio of sums equals the ratio of means.
        p=d.rp[:,:,b]*(sums[:,:,a]/sums[:,:,b])[d.position]
    assert np.min(p)>=0 and np.max(p)<=1
    cost=(p*d.vp[:,:,c]).sum(1)
    if safe:
        cost=(p*d.vp[:,:,c]*(~d.safe)).sum(1)
    elif a==b==c:
        np.testing.assert_allclose(cost,d.est[:,a],rtol=1e-6)
        cost=d.est[:,a]
    score=d.attack.astype('d')-cost
    tie=score==np.maximum.reduceat(score,starts)[d.position]
    win=np.where(tie,d.win_tie,-np.inf)
    top=tie&(win==np.maximum.reduceat(win,starts)[d.position])
    pick=np.minimum.reduceat(np.where(top,np.arange(len(score)),len(score)),starts)
    assert np.array_equal(d.position[pick],np.arange(len(starts)))
    if a==b==c and not safe:
        np.testing.assert_array_equal(d.tile[pick],d.choice[:,a])
        np.testing.assert_array_equal(d.real[pick],d.loss[:,a])
        np.testing.assert_array_equal(d.attack[pick],d.ev[:,a])
    return d.attack[pick].astype('d')-d.real[pick],d.tile[pick]

def effects(i,j,safe=False):
    scores={};moves={}
    for u,v,w in product(range(2),repeat=3):
        h=u+2*v+4*w
        scores[h],moves[h]=hybrid(tuple(j if t else i for t in (u,v,w)),safe)
    # Mean marginal contribution over all six orders of replacement.
    q=scores
    def shap(b):
        return sum((q[s+b]-q[s])/(3*math.comb(2,bin(s).count('1')))
                   for s in range(8) if not (s&b))
    level,profile,amount=[shap(b) for b in (1,2,4)]
    np.testing.assert_allclose(level+profile+amount,q[7]-q[0],atol=1.e-7)
    return dict(total=q[7]-q[0],level=level,profile=profile,amount=amount,profile_minus_level=profile-level,
                only_level=q[1]-q[0],only_profile=q[2]-q[0],only_amount=q[4]-q[0],
                last_level=q[7]-q[6],last_profile=q[7]-q[5],last_amount=q[7]-q[3],
                switch=moves[7]!=moves[0],switch_level=moves[1]!=moves[0],switch_profile=moves[2]!=moves[0],
                switch_amount=moves[4]!=moves[0])

def run():
    rows=[];contr=[];saved={};control=[]
    for i,j in pairs:
        vals=effects(i,j)
        fixed=effects(i,j,True)
        for phase,m in list(groups())[:4]:
            for sub,grp in [('all',m),('riichi',m&d.ri.any(1)),('quiet',m&~d.ri.any(1))]:
                z=grp&~d.fb
                row=dict(comparison=LEVELS[i]+'->'+LEVELS[j],period=phase,table=sub,n=int(z.sum()),games=len(np.unique(d.game[z])))
                est=averages(d.game[z],[v[z] for v in vals.values()])
                saved[i,j,phase,sub]=dict(zip(vals,est))
                for k,v in zip(vals,est):add(row,k,v)
                rows.append(row)
                ctl=dict(comparison=LEVELS[i]+'->'+LEVELS[j],period=phase,table=sub,n=int(z.sum()))
                metrics=['total','level','profile','amount','only_profile','last_profile']
                fs=averages(d.game[z],[fixed[k][z] for k in metrics])
                for k,v in zip(metrics,fs):
                    add(ctl,k,v)
                    add(ctl,'drop_'+k,saved[i,j,phase,sub][k]-v)
                control.append(ctl)
                if sub=='all' or phase=='late':
                    print(row['comparison'],phase,sub,row['n'],[(k,*(round(row[k+t],2) for t in ('','_lo','_hi'))) for k in ('total','level','profile','amount')],flush=True)
    for sub in ('all','riichi','quiet'):
        for phase in ['early','middle','late','all_draws']:
            x=saved[0,1,phase,sub]
            y=saved[1,2,phase,sub]
            row=dict(contrast='bag minus sequence',period=phase,table=sub)
            for k in x:add(row,k,x[k]-y[k])
            contr.append(row)
    write('swaps',rows)
    write('swaps_genbutsu',control)
    write('swap_contrasts',contr)
if __name__=='__main__':
    sums=np.add.reduceat(d.rp,starts,axis=0,dtype='d')
    assert np.min(sums)>0
    run()
