"""Turn, threat, attack and decision comparisons on fixed g=1. Python+NumPy, no simulator."""
from a1_reduce import A,NAMES,LEVELS,load
import csv, time
import numpy as np
from types import SimpleNamespace

def dataset():
    return SimpleNamespace(**{p.stem:np.load(p,mmap_mode='r') for p in A.glob('*.npy')})
d=dataset()
G=len(d.selected)
B=3000
def weights():
    # Keep the original selected/background mixture in every draw.
    rng=np.random.default_rng(20261222)
    W=np.zeros((B,G),np.float64)
    for sel in (False,True):
        ix=np.flatnonzero(d.selected==sel)
        W[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=B)
    return W
W=weights()
pairs=[(0,1),(1,2),(0,2)]
def export(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (A/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        dw=csv.DictWriter(f,fieldnames=keys);dw.writeheader();dw.writerows(rows)
def ci(z):
    obs=z[0]
    x=z[1:]
    finite=x[np.isfinite(x)]
    return [obs,*np.quantile(finite,[.025,.975])] if len(finite) else [obs,np.nan,np.nan]
def add(row,key,z):
    row.update(zip([key,key+'_lo',key+'_hi'],ci(z)))
def boot(sums):
    # row 0 = estimate, following rows = paired match resamples
    return np.vstack([sums.sum(0),W@sums])
def pergame(g,v=None):return np.bincount(g,weights=v,minlength=G)
def averages(g,a):
    agg=boot(np.array([pergame(g)]+[pergame(g,col) for col in a]).T)
    return (agg[:,1:]/np.where(agg[:,0:1]>0,agg[:,0:1],np.nan)).T
def turns(t):
    yield 'overall',t>=0
    yield 'early',(t>=1)&(t<=6)
    yield 'middle',(t>=7)&(t<=12)
    yield 'late',t>=13
    for v in range(19):yield f't{v:02d}',(t==v if v<18 else t>=18)
def groups():
    yield from turns(d.t)
    for group,mask in [('riichi',d.ri.any(1)),('quiet',~d.ri.any(1))]:
        yield group,mask
        for k,z in list(turns(d.t))[1:4]:yield k+'_'+group,mask&z
    for k,z in [('ready',d.sh==0),('one_away',d.sh==1),('two_plus',d.sh>=2),
                ('selected',d.selected[d.game]),('background',~d.selected[d.game]),
                ('ordinary',~(d.declaration|d.ann)),('threat_exists',d.anydanger),
                ('no_threat',~d.anydanger)]:yield k,z

def masked_scores():
    # Give every reader an identical deterministic no-ron rule for own-river tiles.
    # No knowledge of concealed hands enters these new choices.
    pos=d.position
    offsets=np.r_[0,np.cumsum(d.nlegal)[:-1]]
    ch=[];atk=[];risk=[]
    for i in range(3):
        pred=(d.rp[:,:,i]*d.vp[:,:,i]*(~d.safe)).sum(1)
        score=d.attack.astype('d')-pred
        best=np.maximum.reduceat(score,offsets)
        tie=score==best[pos]
        win=np.where(tie,d.win_tie,-np.inf)
        pick=np.minimum.reduceat(np.where(tie&(win==np.maximum.reduceat(win,offsets)[pos]),np.arange(len(pos)),len(pos)),offsets)
        assert (pos[pick]==np.arange(len(offsets))).all()
        ch.append(d.tile[pick]);atk.append(d.attack[pick]);risk.append(d.real[pick])
    return np.stack(ch,1),np.stack(atk,1),np.stack(risk,1)

def main():
    alt,ae,al=masked_scores()
    C=d.choice
    E=d.ev.astype('d');L=d.loss.astype('d')
    Q=E-L
    gap=Q[:,3,None]-Q
    altgap=Q[:,3,None]-(ae.astype('d')-al)
    results=[];moves=[];sensitivity=[]
    boot_facts={}
    for group,mask in groups():
        for unit,flag in [('points',~d.fb),('fallback',d.fb),('all',d.t>=0)]:
            idx=np.flatnonzero(mask&flag)
            if not len(idx):continue
            g=d.game[idx]
            hdr=dict(group=group,unit=unit,games=len(np.unique(g)),positions=len(idx),
                     any_ron=int(d.anydanger[idx].sum()),fallback=int(d.fb[idx].sum()))
            for i in [0,1,2,3,4]:
                z=averages(g,[(L[idx,i]>0),L[idx,i],E[idx,4]-E[idx,i],
                    gap[idx,i],C[idx,i]!=C[idx,3],gap[idx,i]>1e-5])
                row=dict(hdr,policy=NAMES[i])
                for key,val in zip(['claimable','loss','attack_given_up','oracle_gap','different_from_oracle','strict_gap'],z):
                    if unit=='all' and key in ('attack_given_up','oracle_gap'):continue
                    add(row,key,val)
                results.append(row)
            pair_list=pairs+([(4,0),(4,2)] if group in ('overall','early','middle','late','quiet','riichi') else [])
            for i,j in pair_list:
                ch=C[idx,i]!=C[idx,j]
                key=NAMES[i]+'->'+NAMES[j]
                for subset in ['all','changed']:
                    ix=idx if subset=='all' else idx[ch]
                    if not len(ix): continue
                    cost=E[ix,i]-E[ix,j]; saved=L[ix,i]-L[ix,j]
                    value=saved-cost
                    metrics=averages(d.game[ix],[C[ix,i]!=C[ix,j],cost,saved,value,
                        value>1e-5,value< -1.e-5,(L[ix,i]>0).astype(int)-(L[ix,j]>0),
                        (L[ix,i]>0)&(L[ix,j]==0),(L[ix,i]==0)&(L[ix,j]>0),cost>1e-5,cost< -1e-5])
                    row=dict(hdr,comparison=key,subset=subset,changes=int(ch.sum()),n=len(ix),contributing_games=len(np.unique(d.game[ix])))
                    for name,z in zip(['switch','cost','saved','gain','gain_positive','gain_negative','claimable_reduction',
                                       'remove_threat','add_threat','more_defense','more_attack'],metrics):
                        if unit=='all' and name in ('cost','gain','gain_positive','gain_negative'):continue
                        add(row,name,z)
                    moves.append(row)
                    if subset=='all' and unit=='points':
                        boot_facts[(group,key)]=metrics[3]
                if i==4 or unit!='points':continue
                u,v={(0,1):(5,6),(1,2):(7,8),(0,2):(9,10)}[i,j]
                # Swap probability and payment estimates one at a time and average the two orders.
                prob=.5*((Q[idx,v]-Q[idx,i])+(Q[idx,j]-Q[idx,u]))
                pay=.5*((Q[idx,u]-Q[idx,i])+(Q[idx,j]-Q[idx,v]))
                assert np.allclose(prob+pay,Q[idx,j]-Q[idx,i])
                z=averages(g,[prob,pay,altgap[idx,i]-altgap[idx,j],
                    (gap[idx,i]-gap[idx,j])-(altgap[idx,i]-altgap[idx,j]),
                    alt[idx,i]!=alt[idx,j],altgap[idx,i],altgap[idx,j],
                    gap[idx,i]-altgap[idx,i],gap[idx,j]-altgap[idx,j]])
                row=dict(hdr,comparison=key)
                for k,a in zip(['prob_swap','pay_swap','safe_gain','diff_after_mask','safe_switch','safe_gap_i','safe_gap_j',
                                'mask_lift_i','mask_lift_j'],z):add(row,k,a)
                sensitivity.append(row)
    contrast=[]
    for i,j in pairs:
        key=NAMES[i]+'->'+NAMES[j]
        for g,h in [('late','early'),('middle','early'),('late_quiet','early_quiet'),('late_riichi','middle_riichi'),
                    ('riichi','quiet'),('middle_riichi','middle_quiet'),('late_riichi','late_quiet'),
                    ('selected','background')]:
            row=dict(comparison=key,group=g,reference=h)
            add(row,'difference',boot_facts[g,key]-boot_facts[h,key])
            contrast.append(row)
    export('policy',results);export('changes',moves);export('sensitivity',sensitivity);export('contrasts',contrast)
    print('complete',len(results),len(moves),len(sensitivity),len(contrast))
if __name__=='__main__':main()
