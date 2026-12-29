"""Server-only A1 replay. No new games, no training and no post-hoc performance summaries."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import tarfile
import time
from pathlib import Path

import zstandard as zstd
from positions import OUT, ROOT, load_libriichi, np, TILES, BASE, discard_values
from common import _decode_bytes, genbutsu_from_obs, read, save
from data import _canonical_digest
from arena_run import boot, digest, torch
from pay import LEVELS, load_head, infer, checkpoint
from human_fit import reader, FROZEN, JOB

RUN = OUT / 'human_eval_v1' / 'offline'
RUN.mkdir(parents=True,exist_ok=True)
INDEX = ROOT / 'explanation/runs/paper_3090/human_data/index.json'
COLS = ['source_index','event','seat','hand_start','round','kyoku','honba',
        'turn','shanten','actual_discard','own_riichi_declared']
DECISIONS = LEVELS + ['oracle']


def manifest(split):
    old = read(JOB/'inputs.json')
    assert digest(INDEX) == old['sha256_index']
    assert digest(load_libriichi().__file__) == old['native_sha']
    rows = read(INDEX)
    selected = [(i,r) for i,r in enumerate(rows) if r['split']==split]
    assert len(selected)=={'valid':563, 'test':1030}[split]
    assert len({r['block'] for r in rows})==len(rows)
    path = JOB/'source.tar' if split=='valid' else RUN.parent/'test.tar'
    with tarfile.open(path,'r:') as ar:
        loc = {m.name[:-4]:(m.offset_data,m.size) for m in ar if m.isfile() and m.name.endswith('.zst')}
    assert len(loc)==(5817 if split=='valid' else 1030)
    tasks = []
    for i,r in selected:
        if split=='test': assert 'houou-2026.tar::' in r['source']
        tasks.append((i,r,path,*loc[r['sha256']]))
    return tasks


def replay(task):
    i,r,path,offset,size = task
    with path.open('rb') as src:
        src.seek(offset)
        blob=src.read(size)
    assert hashlib.sha256(blob).hexdigest()==r['sha256']
    log = _decode_bytes(blob,r['source'])
    assert _canonical_digest(log)==r['block']
    states=[load_libriichi().state.PlayerState(k) for k in range(4)]
    rows=[]
    drops=single=0
    pending=None
    for idx,e in enumerate(log):
        if e['type']=='start_kyoku':
            origin=idx
            wind='ESWN'.index(e['bakaze'])
            kyoku=e['kyoku']
        # The engine executes the choice, reveals kan dora and then broadcasts
        # the discard. Announcements reset the engine's action mask. Snapshot
        # the choice before the reveal, using the later state only for payout.
        if e['type'] in ('dora','reach_accepted') and pending is None:
            j=idx+1
            while j<len(log) and log[j]['type'] in ('dora','reach_accepted'):
                j+=1
            if j<len(log) and log[j]['type']=='dahai':
                pending=states[log[j]['actor']].encode_obs(4,False)
        if e['type']=='dahai':
            drops+=1
            actor=e['actor']
            st=states[actor]
            announced=pending is not None
            obs,mask=pending if announced else st.encode_obs(4,False)
            pending=None
            played=TILES.index(e['pai'])
            assert mask[played], (i,idx,log[idx-1]['type'])
            legal=np.flatnonzero(mask[:37]).tolist()
            if len(legal)<2:
                single+=1
            else:
                opp=[states[(actor+j)%4] for j in range(1,4)]
                payments=np.array([s.a_ron(actor,legal) for s in opp],np.int32)
                waits=np.array([s.waits for s in opp],bool)
                assert not np.any((payments>0) & ~waits[:,BASE])
                ev,win,outs=discard_values(obs)
                rows.append(dict(id=np.array([i,idx,actor,origin,wind,kyoku,st.honba,st.at_turn,
                    st.shanten,played,int(st.self_riichi_declared)],np.int32),
                    obs=obs.astype(np.float16),legal=mask[:37],pay=payments,waits=waits,announcement=announced,
                    riichi=np.array([s.self_riichi_accepted for s in opp],bool),
                    open_count=np.array([len(s.chis)+len(s.pons)+len(s.minkans) for s in opp],np.int8),
                    ev=ev,win=win,outs=outs))
        raw=json.dumps({k:v for k,v in e.items() if k!='meta'},separators=(',',':'),ensure_ascii=False)
        for st in states: st.update(raw)
    assert rows and len(rows)+single==drops,(i,len(rows),drops)
    out={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    out['counts']=np.array([drops,single,len(rows)],np.int32)
    # Compress the sparse observation tensor only for CPU/GPU worker transport.
    out['obs']=zstd.ZstdCompressor(level=1).compress(out['obs'].tobytes())
    return out


def evaluate(data,models):
    n=len(data['id'])
    obs=np.frombuffer(zstd.ZstdDecompressor().decompress(data.pop('obs')),np.float16).reshape(n,1012,34)
    legal=data['legal']
    data['safe']=genbutsu_from_obs(obs)
    data['tenpai']=data['waits'].any(2)
    data['fallback']=data['ev'].max(1)<=0
    attack=np.where(data['fallback'][:,None],40*data['outs'],data['ev']).astype(np.float32)
    data['attack']=attack
    # Dense candidate arrays are indexed by the simulator's 37 discard IDs.
    # Probabilities for red fives use the base tile. The payment head distinguishes them.
    risks=[]
    for l,(m,h) in models.items():
        parts=[infer(m,h,obs[j:j+256].astype('f'),legal[j:j+256],True) for j in range(0,n,256)]
        for key in parts[0]:
            data[l+'_'+key]=np.concatenate([p[key] for p in parts])
        risks.append((data[l+'_ron']*data[l+'_payment']).sum(1))
    risks.append(data['pay'].sum(1).astype('f'))
    data['risk']=np.stack(risks,1)
    scores=attack[:,None,:].astype('d')-data['risk']
    # Match the reader's secondary preferences, but never reverse distinct scores.
    actions=np.arange(37)
    pref=np.broadcast_to(data['win'][:,None,:],scores.shape)
    best=np.where(legal[:,None,:],scores,-np.inf).max(2,keepdims=True)
    ties=legal[:,None,:] & (scores==best)
    ties &= pref==np.where(ties,pref,-np.inf).max(2,keepdims=True)
    data['choice']=np.where(ties,actions,37).min(2).astype(np.int8)
    data['score']=np.where(legal[:,None,:],scores,0).astype('f')
    return data


def check(d,source):
    ids=d['id']
    n=len(ids)
    assert n>0 and np.all(ids[:,0]==source) and np.all(np.diff(ids[:,1])>0)
    assert d['counts'][0]==d['counts'][1]+n and d['counts'][2]==n
    assert all(np.isfinite(d[k]).all() for k in d if d[k].dtype.kind=='f')
    valid=d['legal']
    assert (valid.sum(1)>=2).all() and valid[np.arange(n),ids[:,9]].all()
    assert d['pay'].shape==(n,3,37) and not ((d['pay']>0)&~valid[:,None,:]).any()
    assert d['choice'].shape==(n,4) and valid[np.arange(n)[:,None],d['choice']].all()
    assert np.array_equal(d['risk'][:,3],d['pay'].sum(1))
    s=d['score']
    assert np.array_equal(s[np.arange(n)[:,None],np.arange(4),d['choice']],
                          np.where(valid[:,None,:],s,-np.inf).max(2))
    for l in LEVELS:
        for field,shape in [('tenpai',(n,3)),('waits',(n,3,34)),('ron',(n,3,37)),('any_ron',(n,34))]:
            z=d[l+'_'+field]
            assert z.shape==shape and z.min()>=0 and z.max()<=1
        assert (d[l+'_payment'][np.broadcast_to(valid[:,None,:],(n,3,37))]>0).all()


def compare_valid(data,i,baseline):
    # Independently check against the previously stored validation labels.
    ref={int(e):y for e,y in baseline[i]}
    assert ref
    current={int(e):y for e,y in zip(data['id'][:,1],data['pay'])}
    assert all(e in current and np.array_equal(y,current[e]) for e,y in ref.items())
    return len(ref)


def conf(tasks):
    hashes={}
    for level in LEVELS:
        item=read(JOB/(level+'-done.json'))
        assert item['reload_verified']
        assert digest(checkpoint(level,True))==item['sha256']
        assert digest(FROZEN/(level+'.pt'))==item['frozen_sha']
        hashes[level]=[item['frozen_sha'],item['sha256']]
    return dict(input_index_sha=digest(INDEX),archive_sha=digest(tasks[0][2]),
        native_sha=digest(load_libriichi().__file__),weights=hashes,gamma=1.0,
        scripts={x:digest(Path(__file__).parent/x) for x in ['human_eval.py','pay.py','human_fit.py']},
        id_columns=COLS,order=DECISIONS,counts=['all_discards','forced','evaluated'],
        source_ids=[t[0] for t in tasks],tiles=TILES,opponents='relative seats +1,+2,+3',
        eligibility='at least two legal discard IDs just before dahai, including declaration discards',
        target='hand value if legal ron, excluding ura, honba, deposits and pao; add over seats',
        choice='maximum attack-risk, ties by win probability then lower action ID; use legal mask',
        fallback='40 times outs when max single-player value is nonpositive; separate from points',
        torch=str(torch.__version__))


def path_for(i):
    return RUN/'raw'/f'{i:05d}.npz'


def run(args):
    validation=args.mode=='validate'
    tasks=manifest('valid' if validation else 'test')
    cfg=conf(tasks)
    cpath=RUN/('validation_config.json' if validation else 'config.json')
    if cpath.exists():assert read(cpath)==cfg,'Different input or code; isolate this run'
    elif args.rank==0:save(cpath,cfg)
    if args.mode=='verify':
        totals=np.zeros(3,'int64')
        seats=set()
        results={}
        assert len(list((RUN/'raw').glob('*.npz')))==len(tasks)
        for i,*_ in tasks:
            path=path_for(i)
            with np.load(path,allow_pickle=False) as f: data=dict(f)
            check(data,i)
            seats.update(data['id'][:,2].tolist())
            totals+=data['counts']
            results[path.name]=digest(path)
        assert seats==set(range(4))
        save(RUN/'sha256.json',results)
        out=dict(games=len(results),counts=totals.tolist(),missing=0,duplicates=0,invalid=0,
                 partial_files=len(list((RUN/'raw').glob('*.partial'))),config_sha=digest(cpath))
        assert not out['partial_files']
        save(RUN/'complete.json',out)
        print(out,flush=True)
        return
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(args.rank)
    if not validation:
        assert all((RUN/f'validate{j}.json').exists() for j in (0,1))
    (RUN/'raw').mkdir(exist_ok=True)
    tasks=tasks[:4 if validation else 32 if args.mode=='pilot' else 1030][args.rank::2]
    pending=[t for t in tasks if validation or not path_for(t[0]).is_file()]
    tic=time.monotonic()
    ref={}
    if validation:
        with np.load(JOB/'labels/valid-00000.npz',allow_pickle=False) as f:
            for row,y in zip(f['id'],f['pay']):ref.setdefault(int(row[0]),[]).append((row[2],y))
    with mp.get_context('fork').Pool(min(len(pending) or 1,4)) as pool:
        it=pool.imap(replay,pending,chunksize=1)
        boot()
        models={l:(reader(l),load_head(l,True)) for l in LEVELS}
        positions=verified=0
        for j,t in enumerate(pending,1):
            d=evaluate(next(it),models)
            i=t[0]
            check(d,i)
            if validation:
                verified+=compare_valid(d,i,ref)
            else:
                target=path_for(i)
                temp=target.with_suffix('.partial')
                with temp.open('wb') as fp:np.savez(fp,**d)
                temp.replace(target)
            positions+=len(d['id'])
            if j==1 or j%16==0 or j==len(pending):
                print(time.ctime(),args.mode,args.rank,j,'/',len(pending),'games',
                      positions,'decisions',round(time.monotonic()-tic,2),'seconds',flush=True)
    result=dict(new_games=len(pending),completed=len(tasks),decisions=positions,
                elapsed=time.monotonic()-tic,verified_validation_rows=verified,gpu=args.rank)
    save(RUN/f'{args.mode}{args.rank}.json',result)
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['validate','pilot','full','verify'])
    p.add_argument('rank',type=int,choices=[0,1])
    run(p.parse_args())
