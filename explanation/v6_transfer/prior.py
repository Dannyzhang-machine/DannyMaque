"""Pack only necessary rank/score information from existing games on the 4080 node."""
from pathlib import Path
import itertools,json
import numpy as np
from jobs import HERE, A,B,F,lines,KEY,SEED,common
EX=HERE.parent
v2=EX/'v2/results/D1/parts'
v4=EX/'v4_final/results'
v5=EX/'v5_h_overnight/results'
def load(d,pos):
    vals=[]
    for f in sorted(d.glob('*.npz')):
        with np.load(f,allow_pickle=False) as z:
            k=sum(len(v) for v in vals)
            np.testing.assert_array_equal(z['seeds'],SEED+np.arange(k,k+len(z['seeds'])))
            vals.append(np.stack([z[key][:,np.arange(4),(np.arange(4)+pos)%4] for key in ('ranks','scores')],axis=-1))
    return np.concatenate(vals)
def history():
    rows={}
    for focal in (A,B,'saint3'):
        for other in [B,*common]:
            if focal==other:continue
            tag=f'{focal}__{other}'
            d=v2/tag if (v2/tag).is_dir() else v4/'F1/parts'/tag
            vals=load(d,0)
            assert vals.shape==(200,4,2)
            rows[tag]=vals
    for i,line in enumerate(lines):
        if len(set(line)&{A,B})!=1:continue
        name=A if A in line else B
        chunks=[]
        for folder,offset in [(v4/'F2/parts',0),(v5/'H4_f2_ext/parts',300)]:
            for part in sorted((folder/f'L{i:02d}').glob('*.npz')):
                with np.load(part,allow_pickle=False) as z:
                    assert list(z['lineup'])==line
                    assert np.array_equal(z['seeds'],SEED+25*len(chunks)+np.arange(25))
                    pos=z['order']==line.index(name)
                    assert np.array_equal(np.where(pos)[1],(np.arange(4)+line.index(name))%4)
                    chunks.append(np.stack([z[key][:,pos] for key in ('ranks','scores')],axis=-1))
        v=np.concatenate(chunks)
        assert v.shape==(600,4,2)
        rows[f'L{i:02d}']=v
    # Existing tables where both players were present. They share the same
    # wall identifiers with the matched replacements, but have different opponents.
    leads=[]
    for i,line in enumerate(lines):
        if not {A,B}.issubset(line):continue
        items=[]
        for folder in [v4/'F2/parts',v5/'H4_f2_ext/parts']:
            for part in sorted((folder/f'L{i:02d}').glob('*.npz')):
                with np.load(part,allow_pickle=False) as z:
                    assert list(z['lineup'])==line
                    assert np.array_equal(z['seeds'],SEED+25*len(items)+np.arange(25))
                    r=z['ranks'].astype(float)
                    loc=z['order']
                    items.append((r[:,loc==line.index(B)]-r[:,loc==line.index(A)]).mean(1))
        leads.append(np.concatenate(items))
    rows['original_shared_leads']=np.array(leads)
    assert rows['original_shared_leads'].shape==(11,600)
    assert np.isclose(np.mean(rows['original_shared_leads']),.026553030303030304)
    return rows
def tournament():
    folder=EX.parent/'training/selfplay_v2_20261119/runs/resume140_nokl/tournament_it00240'
    res=json.loads((folder/'results.json').read_text())
    n=res['names']
    a,b=n.index('new'),n.index(B)
    others=sorted(set(range(6))-{a,b})
    trios=list(itertools.combinations(others,3))
    paired={}
    direct=np.zeros(200)
    totals=np.zeros(200)
    for f in (folder/'parts').glob('*.json'):
        data=json.loads(f.read_text())
        seed=data['seed_index']
        for seat, (scores,ranks) in zip(data['seats'],data['games']):
            assert sorted(ranks)==[0,1,2,3] and sum(scores)==100000
            if a in seat and b in seat:
                direct[seed]+=ranks[seat.index(b)]-ranks[seat.index(a)]
                totals[seed]+=1
            elif a in seat or b in seat:
                idx=a if a in seat else b
                j=seat.index(idx)
                seat[j]=-1
                key=(seed,tuple(seat))
                cell=paired.setdefault(key,{})
                assert idx not in cell
                cell[idx]=[ranks[j],scores[j]]
    assert (totals==144).all() and len(paired)==19200
    diff=np.zeros((4,200,2))
    cnt=np.zeros((4,200))
    for (s,seat),cell in paired.items():
        t=trios.index(tuple(sorted(set(seat)-{-1})))
        cnt[t,s]+=1
        diff[t,s]+=np.array([cell[b][0]-cell[a][0],cell[a][1]-cell[b][1]])
    assert (cnt==24).all()
    return dict(tournament_gains=diff/24,tournament_direct=direct/totals,
                tournament_trios=[[n[j] for j in t] for t in trios])
if __name__=='__main__':
    rows={**history(),**tournament()}
    np.savez_compressed(HERE/'prior.npz',**rows)
    print('homogeneous and mixed reference, tournament',len(rows),'arrays')
