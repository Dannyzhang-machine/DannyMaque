"""Train only human conditional-ron heads on two GPUs. No matches, no 2026 evaluation."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from pay import LEVELS, PredictorConfig, RiverPredictor, extra, hidden, feat, head, checkpoint
from arena_run import BASE, OUT, DEV, torch, np, digest, save, read, boot

JOB = OUT / 'human_only'
FROZEN = BASE / 'explanation/runs/fix_3090/human_models'
CFG = dict(seed=20261221, epochs=40, patience=5, batch=2048, lr=0.002, scale=5200.,
           target='Legal ron hand points before ura, honba, pao and deposits',
           validation='MSE over positive (decision,opponent,discard) labels; split by original match',
           split='paper_3090/human_data/index.json; 2024 and 2025 only')

def now(*args):
    print(time.ctime(),*args,flush=True)

def wait(path):
    until=time.monotonic()+900
    while not path.is_file():
        if (JOB/'labels_error.json').exists():raise RuntimeError('See labels_error.json')
        if time.monotonic()>until:raise TimeoutError(path)
        time.sleep(1)

def reader(level):
    raw=torch.load(FROZEN/(level+'.pt'),weights_only=True,map_location='cpu')
    model=RiverPredictor(PredictorConfig(**raw['config']))
    assert model.cfg.level==level
    model.load_state_dict(raw['weights'])
    return model.to(DEV).eval().requires_grad_(False)

def load_part(name):
    path=JOB/'labels'/name
    wait(path)
    with np.load(path,allow_pickle=False) as f:
        o=f['obs']
        y=f['pay']
        ids=f['id']
    assert len(o)==len(y)==len(ids) and o.shape[1:]==(1012,34)
    return o,y,ids

@torch.no_grad()
def cache(name, models, bundle, dest):
    o,y,ids=bundle
    z={k:[] for k in models}
    z.update(target=[],row=[])
    for offset in range(0,len(o),384):
        obs=o[offset:offset+384].astype(np.float32)
        v=y[offset:offset+384]
        i,j,k=np.nonzero(v)
        it,jt,kt=[torch.as_tensor(a,dtype=torch.long,device=DEV) for a in (i,j,k)]
        x=torch.as_tensor(obs,device=DEV)
        u=torch.as_tensor(extra(obs),device=DEV)
        for level,m in models.items():
            a=hidden(m,x)
            prob=m.ron_head(a).sigmoid()
            vec=feat(a,prob,u,it,jt,kt)
            z[level].append(vec.cpu().numpy())
        z['target'].append(v[i,j,k])
        z['row'].append(np.column_stack((ids[i+offset,0],ids[i+offset,2],ids[i+offset,3],j,k)))
    arrays={key:np.concatenate(vals) for key,vals in z.items()}
    n=len(arrays['target'])
    assert all(len(x)==n and np.isfinite(x).all() for x in arrays.values())
    assert arrays['target'].min()>0 and all(arrays[l].shape==(n,394) for l in models)
    tmp=dest.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez(f,**arrays)
    tmp.replace(dest)
    return n

def features(rank):
    manifest=read(JOB/'inputs.json')
    files=list(manifest['parts'])[rank::2]
    target=JOB/'features'
    target.mkdir(exist_ok=True)
    models={l:reader(l) for l in LEVELS}
    now('frozen readers loaded',rank,len(files))
    remaining=[name for name in files if not (target/name).exists()]
    if remaining:
        with ThreadPoolExecutor(max_workers=1) as io:
            pending=io.submit(load_part,remaining[0])
            for j,name in enumerate(remaining):
                data=pending.result()
                if j+1<len(remaining):pending=io.submit(load_part,remaining[j+1])
                n=cache(name,models,data,target/name)
                if j%16==0 or j+1==len(remaining):now('features',j+1,len(remaining),name,n)
    del models
    torch.cuda.empty_cache()
    save(JOB/f'features{rank}.json',dict(count=len(files),device=os.environ['CUDA_VISIBLE_DEVICES']))
    wait(JOB/'labels_done.json')
    wait(JOB/f'features{1-rank}.json')

def matrix(level,split,counts):
    n=counts[split+'_labels']
    x=torch.empty((n,394),device=DEV)
    y=torch.empty(n,device=DEV)
    off=0
    for name,records in read(JOB/'inputs.json')['parts'].items():
        if not name.startswith(split+'-'):continue
        with np.load(JOB/'features'/name,allow_pickle=False) as d:
            target=d['target']
            assert np.isin(d['row'][:,0],records).all()
            hi=off+len(target)
            x[off:hi].copy_(torch.from_numpy(d[level]))
            y[off:hi].copy_(torch.from_numpy(target).float())
            off=hi
    assert off==n
    return x,y/CFG['scale']

def store_best(level, model, avg, std, evidence, example, valid_y):
    import copy
    saved=copy.deepcopy(model).eval()
    with torch.no_grad():
        # Fold train-only normalization into the first affine layer so pay.load_head works unchanged.
        saved[0].weight.div_(std)
        saved[0].bias.sub_(saved[0].weight@avg)
        check=saved(example).flatten()
        expected=model((example-avg)/std).flatten()
        assert torch.allclose(check,expected,atol=1e-4,rtol=1e-4)
        assert torch.isfinite(check).all()
    path=checkpoint(level,True)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    torch.save(dict(params=saved.cpu().state_dict(),human=True,level=level,**CFG,**evidence),tmp)
    tmp.replace(path)

def fit(level):
    stats=read(JOB/'labels_done.json')
    torch.manual_seed(CFG['seed'])
    now('loading',level)
    x,y=matrix(level,'train',stats)
    v,t=matrix(level,'valid',stats)
    std,avg=torch.std_mean(x,dim=0)
    std=std.clamp_min(0.02)
    x.sub_(avg).div_(std)
    valid=(v-avg)/std
    m=head().to(DEV)
    opt=torch.optim.AdamW(m.parameters(),lr=CFG['lr'],fused=True)
    best=float('inf')
    best_at=0
    evidence=dict(n=len(y),n_valid=len(t),frozen_sha=digest(FROZEN/(level+'.pt')),
                  input_sha=digest(JOB/'inputs.json'),script_sha=digest(__file__))
    now('fitting',level,evidence)
    with (JOB/f'{level}-epochs.jsonl').open('w') as log:
        for epoch in range(1,CFG['epochs']+1):
            m.train()
            error=torch.zeros((),device=DEV)
            for ids in torch.randperm(len(y),device=DEV).split(CFG['batch']):
                loss=torch.nn.functional.mse_loss(m(x[ids]).flatten(),y[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                error.add_(loss.detach()*len(ids))
            m.eval()
            with torch.no_grad():
                pred=m(valid).flatten()
                mse=(pred-t).square().mean().item()*CFG['scale']**2
                tr=error.item()/len(y)*CFG['scale']**2
            assert np.isfinite(mse) and np.isfinite(tr)
            if mse<best:
                best=mse
                best_at=epoch
                store_best(level,m,avg,std,dict(evidence,best_epoch=epoch,valid_mse=best),v[:512],t[:512])
            item=dict(epoch=epoch,train_mse=tr,valid_mse=mse,best_epoch=best_at)
            print(json.dumps(item),file=log,flush=True)
            now(level,'epoch',epoch,'best',best_at,'val_mse',round(mse,1))
            if epoch-best_at>=CFG['patience']:break
    path=checkpoint(level,True)
    ck=torch.load(path,weights_only=True,map_location='cpu')
    assert ck['best_epoch']==best_at and ck['frozen_sha']==evidence['frozen_sha']
    h=head().to(DEV)
    h.load_state_dict(ck['params'])
    with torch.no_grad():
        value=(h(v).flatten()-t).square().mean().item()*CFG['scale']**2
    assert np.isclose(value,best,rtol=2e-5),(value,best)
    save(JOB/(level+'-done.json'),dict(level=level,epochs_run=epoch,best_epoch=best_at,
            end='patience' if epoch-best_at>=CFG['patience'] else 'limit',
            gpu=os.environ['CUDA_VISIBLE_DEVICES'],sha256=digest(path),reload_verified=True,**evidence))
    now('verified',level,path)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('rank',type=int,choices=[0,1])
    rank=p.parse_args().rank
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(rank)
    boot()
    desc=dict(CFG,rank=rank,device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
              weights={k:digest(FROZEN/(k+'.pt')) for k in LEVELS},
              code={s:digest(Path(__file__).parent/s) for s in ['human_fit.py','human_samples.py','pay.py','positions.py']})
    config=JOB/f'fit{rank}.json'
    if config.exists() and read(config)!=desc:raise RuntimeError('Run configuration changed')
    save(config,desc)
    features(rank)
    for level in (['L0','L0_bag'] if rank==0 else ['L1']):
        if not (JOB/(level+'-done.json')).exists():
            fit(level)
            torch.cuda.empty_cache()
    now('complete',rank)
