"""Extract human counterfactual ron hand scores in the original, game-disjoint splits."""
from pathlib import Path
import os
import sys
import time
import json
import hashlib
import tarfile
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from positions import OUT, ROOT, encode, packed, np, save, load_libriichi
from common import _decode_bytes
from data import _canonical_digest

job = OUT / 'human_only'
dest = job / 'labels'
index = ROOT / 'explanation/runs/paper_3090/human_data/index.json'
source = job / 'source.tar'
chunk = 16

def extract(task):
    name,entries = task
    path = dest / name
    if path.exists():
        with np.load(path) as data:
            assert data['sources'].tolist() == [r['sha256'] for r in entries]
            return len(entries),len(data['id']),int(np.count_nonzero(data['pay']))
    rows = []
    with source.open('rb') as f:
        for r in entries:
            f.seek(r['offset'])
            raw = f.read(r['size'])
            assert hashlib.sha256(raw).hexdigest() == r['sha256']
            log = _decode_bytes(raw,r['source'])
            assert _canonical_digest(log)==r['block']
            rows.extend(encode(log,None,r['record'],-1,'human_train'))
    assert rows, name
    assert all(np.all((x['pay']==0) | x['mask'][None,:37]) for x in rows)
    packed(path,rows,sources=np.array([r['sha256'] for r in entries]))
    return len(entries),len(rows),sum(int(np.count_nonzero(x['pay'])) for x in rows)

def run():
    os.environ['RAYON_NUM_THREADS']='1'
    assert hasattr(load_libriichi().state.PlayerState,'a_ron')
    dest.mkdir(parents=True,exist_ok=True)
    records = json.loads(index.read_bytes())
    assert len({r['block'] for r in records})==len(records)
    with tarfile.open(source) as f:
        lookup={m.name[:-4]:(m.offset_data,m.size) for m in f if m.isfile() and m.name.endswith('.zst')}
    items=[]
    for i,r in enumerate(records):
        if r['split'] not in ['train','valid']: continue
        assert any('houou-'+year+'.tar::' in r['source'] for year in ('2024','2025'))
        offset,size=lookup[r['sha256']]
        items.append(dict(record=i,offset=offset,size=size,**r))
    assert len(lookup)==len(items) and Counter(i['split'] for i in items)=={'train':5254,'valid':563}
    tasks=[]; chunks={}
    for split in ('valid','train'):
        group=[r for r in items if r['split']==split]
        for j in range(0,len(group),chunk):
            name=f'{split}-{j:05d}.npz'
            sub=group[j:j+chunk]
            tasks.append((name,sub))
            chunks[name]=[r['record'] for r in sub]
    manifest=dict(sha256_index=hashlib.sha256(index.read_bytes()).hexdigest(),
                  sha256_archive=hashlib.sha256(source.read_bytes()).hexdigest(),
                  native_sha=hashlib.sha256(Path(load_libriichi().__file__).read_bytes()).hexdigest(),
                  record_ids='zero-based in original index.json',parts=chunks,
                  target='conditional hand points for each legal ron, excluding hidden ura, honba, deposits and pao')
    if (job/'inputs.json').exists():assert json.loads((job/'inputs.json').read_bytes())==manifest
    save(job/'inputs.json',manifest)
    start=time.monotonic()
    print(time.ctime(),len(items),'sources',len(tasks),'parts',flush=True)
    counts=Counter()
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('fork')) as pool:
        for i,(ng,npos,nlabels) in enumerate(pool.map(extract,tasks)):
            split=tasks[i][0].split('-')[0]
            counts[split+'_games']+=ng
            counts[split+'_positions']+=npos
            counts[split+'_labels']+=nlabels
            if i%12==0 or i+1==len(tasks):
                print(time.ctime(),i+1,'/',len(tasks),'elapsed',round(time.monotonic()-start,1),counts,flush=True)
    save(job/'labels_done.json',dict(counts))
if __name__=='__main__':
    try:run()
    except BaseException as exc:
        save(job/'labels_error.json',dict(error=repr(exc)))
        raise
