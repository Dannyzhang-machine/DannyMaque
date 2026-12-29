"""Independent checks from scores, seating permutations and original research summaries."""
from pathlib import Path
from collections import defaultdict,Counter
import json,numpy as np
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/'docs/reports/20261214-transfer'
def read(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))
def same(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-11)
def originals():
    z=np.load(OUT/'prior.npz',allow_pickle=False)
    matchfile=REPO/'paper/data_summaries/20261205_final/F1_matrix_boot.npz'
    if matchfile.is_file():
        with np.load(matchfile,allow_pickle=False) as f:
            p=list(f['names'])
            for k in z.files:
                if '__' not in k:continue
                a,b=k.split('__')
                same(1.5-z[k][:,:,0].mean(1),f['V'][p.index(a),p.index(b)])
    data=read(OUT/'scoring.json')
    raw=[]
    for opp in data['opponents']:
        def vals(n):
            v=z[n+'__'+opp]
            r=v[:,:,0]
            bonus=np.array([135,65,-5,-255])[r]
            points=np.ceil((v[:,:,1]-25000)/1000)
            return np.stack([1.5-r,bonus,bonus+points,r==3,points]).mean((1,2))
        raw.append(vals('it240')-vals('saint3'))
    same(raw,data['cell_means'])
    y=np.load(OUT/'reader.npz',allow_pickle=False)['counts']
    assert len(y)==530
    orig=REPO/'paper/data_summaries/20261129_v2/C2/parts'
    if orig.is_dir():
        refs=[]
        for file in sorted(orig.glob('*.json')):
            for game in read(file)['game_blocks']:
                r=np.zeros((6,5))
                for (player,model),v in game['rows']:
                    if model=='L1': r[int(player[1:])-1]=v[0],v[1],v[4],v[2]-v[3],v[5]-v[6]
                refs.append(r)
        same(refs,y[:,:,[0,1,4,5,8]])
    rates=read(OUT/'reader.json')['equal_player_percent']
    for i,k in enumerate(['target_only_objective','attack_and_target','all_risks','full']):
        totals=y.sum(axis=0)
        same((100*totals[:,1+i]/totals[:,0]).mean(),rates[k]['mean'])
    assert np.all(y[:,:,4]==y[:,:,12])
    assert np.all(y[:,:,1]==y[:,:,9]+y[:,:,10])
    assert np.all(y[:,:,4]==y[:,:,9]+y[:,:,11])
    same((y[:,:,0].sum(),y[:,:,4].sum(),y[:,:,9].sum()),[62202,1988,237])
    print('Prior ranks, scoring, and 530 player-history blocks checked')
    return z

def check():
    z=originals()
    res=read(OUT/'results.json')
    lines=read(HERE.parent/'v5_h_overnight/lineups.json')['lineups']
    cells=defaultdict(dict)
    counts=Counter()
    owners={}
    for node in ['node25','node70']:
        with np.load(OUT/(node+'.npz'),allow_pickle=False) as f:
            tags,ranks,scores=f['tags'],f['ranks'],f['scores']
            assert len(set(tags))==len(tags)
            # The engine resolves tied scores by original seat number.
            rebuilt=np.argsort(np.argsort(-scores,axis=-1,kind='stable'),axis=-1)
            np.testing.assert_array_equal(rebuilt,ranks)
            assert (scores.sum(axis=-1)==100000).all()
            for tag,r in zip(tags,rebuilt):
                stage,cell,j=tag.split('/')
                if node=='node70': assert stage=='target'
                idx=0
                if stage=='mixed':
                    table=lines[int(cell[1:])]
                    idx,=[t for t,n in enumerate(table) if n in ('rl_v1','it240')]
                if stage=='target':
                    role,opp=cell.split('__')
                    assert role in ('pi0','q_g1a')
                    k=int(j)//(200 if opp=='Clone_Furo' else 25)
                    assert owners.setdefault(k,node)==node
                # Undo rotations before reading the focal column.
                rank=sum(np.roll(r[:,d,:],-d,axis=1)[:,idx] for d in range(4))/4
                assert int(j) not in cells[(stage,cell)]
                cells[(stage,cell)][int(j)]=rank
                counts[stage]+=100
    assert counts==dict(mixed=45600,hom=25600,target=102400)
    assert sorted(owners)==list(range(32))
    def get(stage,key,start,n):
        rows=cells.pop((stage,key))
        assert sorted(rows)==list(range(start,start+n,25))
        return np.concatenate([rows[j] for j in sorted(rows)])
    tr=res['transfer']
    mono={}
    for name,mu in tr['homogeneous'].items():
        def avg(p):
            key=p+'__'+name
            return (z[key][:,:,0].sum()/4+get('hom',key,200,400).sum())/600
        mono[name]=avg('rl_v1')-avg('it240')
        same(mono[name],mu)
    assert len(mono)==8
    mix=defaultdict(list)
    for i,t in enumerate(lines):
        if ('it240' in t)==('rl_v1' in t): continue
        key=f'L{i:02d}'
        change=(z[key][:,:,0].mean()-get('mixed',key,0,600).mean())*(1 if 'rl_v1' in t else -1)
        same(change,tr['by_order'][str(i+1)])
        mix[tuple(sorted(set(t)-{'it240','rl_v1'}))].append(change)
    assert len(mix)==18
    S=tr['intervals']['pooled']
    same(z['original_shared_leads'].mean(),S['shared_lead']['mean'])
    same(S['mixed']['mean']-.75*S['shared_lead']['mean'],S['mixed_less_scaled_shared']['mean'])
    same(S['mixed']['mean'],np.mean([np.mean(x) for x in mix.values()]))
    same(S['delta']['mean'],np.mean([np.mean(x)-np.mean([mono[n] for n in h]) for h,x in mix.items()]))
    contrast={}
    variances={}
    # Fixed seeding rule in jobs.py. Check wall reuse independently of the tag reader.
    from jobs import target,NEW_KEY
    events=defaultdict(list)
    for tag,names,start,key in target():
        assert key==NEW_KEY and len(set(names[1:]))==1
        for wall in range(start,start+25):
            events[wall].append((names[0],names[1]))
    assert len(events)==12800
    assert all(len(v)==2 and {a for a,_ in v}=={'pi0','q_g1a'} and v[0][1]==v[1][1] for v in events.values())
    for name,q in res['target']['cells'].items():
        size=6400 if name=='Clone_Furo' else 800
        v=get('target','pi0__'+name,0,size)-get('target','q_g1a__'+name,0,size)
        same(v.mean(),q['mean'])
        contrast[name]=v.mean()
        devices=np.repeat([owners[k] for k in range(32)],size//32)
        variances[name]=sum(len(piece)*piece.var(ddof=1) for node in set(devices)
                            for piece in (v[devices==node],))/len(v)**2
    T=contrast.pop('Clone_Furo')
    same(res['target']['extra']['mean'],T-np.mean(list(contrast.values())))
    error=np.sqrt(variances.pop('Clone_Furo')+sum(variances.values())/64)
    normal=T-np.mean(list(contrast.values()))+np.array([-1,1])*1.96*error
    assert np.max(np.abs(normal-res['target']['extra']['ci95']))<.002
    print('12,800 paired target/control walls, independent normal interval',normal)
    assert not cells
    print('New games verified',dict(counts),'target stripes by node',dict(Counter(owners.values())))
if __name__=='__main__':check()
