"""Output columns, public information and assignments for two independent validations."""
from pathlib import Path
import numpy as np
import itertools as it
import json,gzip
from layout8 import OPP,PERM,T
NEW_POL=('pi0','rl_v1','it240','q_g1a')
NEW_OPP=('saint3','S42','MortalC','q_g1b')
STUDY={'obs':(48,11,2612172000,0x56384F42),'extra':(144,16,2612174000,0x56384F55)}
TIME=(1,4,8,0)
LABELS=('hands','discard','tsumogiri','early_discard','early_tsumogiri','early_honor','early_terminal',
        'chi','pon','open_kan','open_hands','reach','late_reach','closed_kan','called_early','riichi_discard')
def rosters(mode,b):
    """Roster IDs include all six permutations of the three distinct slots."""
    if mode=='extra':
        return [tuple(tr[j] for j in PERM[b%6]) for tr in T[4:]]
    assert mode=='obs'
    base=[tuple(tr[j] for j in PERM[b%6]) for tr in T]
    order=list(it.product(range(4),range(3)))
    np.random.default_rng(170520+b//12).shuffle(order)
    one,shift=order[b%12]
    for j,x in enumerate(i for i in range(4) if i!=one):
        row=[x,x,x]
        row[(shift+j)%3]=one
        base.append(tuple(row))
    return base

def assignment(mode,b,cell):
    row=rosters(mode,b)
    _,_,seed,key=STUDY[mode]
    i,j=divmod(cell,len(row))
    assert cell<STUDY[mode][1] and 0<=b<STUDY[mode][0]
    program='it240' if mode=='obs' else NEW_POL[i]
    names=OPP if mode=='obs' else NEW_OPP
    return [program]+[names[k] for k in row[j]],seed+b*25,key

def summarize(path,focal):
    # Allowlist only. No game metadata, hidden hands, outcomes, scores,
    # agent names or search statistics reach the public observation.
    totals=np.zeros((4,len(LABELS)),np.int16)
    marks={}
    n=0
    with gzip.open(path,'rt',encoding='utf-8') as fp:
        for line in fp:
            if not line.strip():continue
            ev=json.loads(line)
            event=ev['type']
            if event=='start_kyoku':
                n+=1
                totals[:,0]+=1
                turn=np.zeros(4,int)
                opened=np.zeros(4,bool)
                reach=np.zeros(4,bool)
                continue
            if event=='end_kyoku':
                if n in TIME:marks[n]=totals.copy()
                continue
            if event not in ('dahai','chi','pon','daiminkan','ankan','reach'):continue
            a=int(ev['actor'])
            row=totals[a]
            if event=='dahai':
                tile=ev['pai']
                draw=int(bool(ev['tsumogiri']))
                turn[a]+=1
                row[1]+=1
                row[2]+=draw
                if turn[a]<=6:
                    row[3]+=1
                    row[4]+=draw
                    row[5]+=int(tile[0] in 'ESWNPFC')
                    row[6]+=int(tile[0] in '19')
                row[15]+=int(reach[a])
            elif event=='reach':
                row[11]+=1
                row[12]+=int(turn[a]>=9)
                reach[a]=True
            elif event=='ankan':
                row[13]+=1
            else:
                row[{'chi':7,'pon':8,'daiminkan':9}[event]]+=1
                if not opened[a]:
                    opened[a]=True
                    row[10]+=1
                    row[14]+=int(turn[a]<6)
    assert n>0 and np.all(totals[:,0]==n)
    assert all(k in marks for k in [1,4,8] if k<=n)
    out=np.stack([marks.get(k,totals) for k in TIME])[:,[(focal+i)%4 for i in [1,2,3]]]
    assert (np.diff(out,axis=0)>=0).all()
    return out
def test_layout():
    from collections import Counter
    for mode,(blocks,cells,base,key) in STUDY.items():
        assert blocks%12==0
        for pre in range(0,blocks,12):
            x=np.array([rosters(mode,b) for b in range(pre,pre+12)])
            start=0 if mode=='extra' else 4
            for j in range(start,start+4):
                c=Counter(tuple(row) for row in x[:,j])
                assert len(c)==6 and set(c.values())=={2}
            if mode=='obs':
                c=Counter(tuple(row) for row in x[:,8:].reshape(-1,3))
                assert len(c)==36 and all(len(set(row))==2 for row in c)
        print('validated',mode,blocks*cells*100)
if __name__=='__main__':test_layout()
