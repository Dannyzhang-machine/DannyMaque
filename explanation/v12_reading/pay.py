"""Frozen A readers + separate conditional score regressions, no result aggregation."""
import argparse, time, os
from arena_run import DEV,OUT,WT,torch,np,save,read,digest,boot
from common import BASE,apply_obs_mask,opp_open_count_from_obs,opp_riichi_from_obs,genbutsu_from_obs
from predict import RiverPredictor,PredictorConfig
from reader import estimate_opponent_losses
from torch import nn
from torch.nn import functional as F

LEVELS=['L0','L0_bag','L1']
def reader(level,human=False,device=DEV):
    path=(OUT/'human_weights' if human else WT)/(level+'.pt')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    mdl=RiverPredictor(PredictorConfig(**ck['config']))
    assert mdl.cfg.level==level
    mdl.load_state_dict(ck['weights'])
    return mdl.eval().requires_grad_(False).to(device)

def head():
    return nn.Sequential(nn.Linear(192*2+10,96),nn.SiLU(),nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1),nn.Softplus())

def checkpoint(level,human=False):
    return OUT/('human_pay' if human else 'ai_pay')/(level+'.pt')

def load_head(level,human=False):
    ck=torch.load(checkpoint(level,human),weights_only=True,map_location='cpu')
    assert ck['level']==level and ck['human']==human
    h=head()
    h.load_state_dict(ck['params'])
    return h.eval().to(DEV)

def extra(obs):
    wind=np.argmax(obs[:,26,27:31],axis=1)
    dealer=(wind[:,None]+np.arange(1,4))%4==0
    return np.stack([dealer,opp_riichi_from_obs(obs),obs[:,719:722,0]*12,
                     opp_open_count_from_obs(obs)],-1).astype(np.float32)

@torch.no_grad()
def hidden(m,obs):
    x=apply_obs_mask(obs,m.cfg.level)
    x=m.stem(x)+m.tile_pos[None]
    for layer in m.blocks:x=layer(x)
    return F.silu(m.trunk_norm(x))

def feat(x,p,meta,i,j,k):
    b=torch.as_tensor(BASE,device=x.device)[k]
    return torch.cat([x[i,:,b],x.mean(-1)[i],meta[i,j],F.one_hot(j,3).float(),
                      (k>=34).float()[:,None],p[i,j,b,None],x.new_tensor([4,13,22])[None].eq(b[:,None]).any(1).float()[:,None]],1)

def fit(level,paths,human,tag=''):
    torch.manual_seed(20261221)
    m=reader(level,human)
    xx=[];yy=[]
    for ix,path in enumerate(paths):
        with np.load(path) as d:
            o=d['obs'];labels=d['pay']
        for offset in range(0,len(o),256):
            ob=o[offset:offset+256].astype('f')
            y=labels[offset:offset+256]
            i,j,k=np.nonzero(y)
            if len(i)==0:continue
            x=hidden(m,torch.as_tensor(ob,device=DEV))
            p=m.ron_head(x).sigmoid()
            features=feat(x,p,torch.as_tensor(extra(ob),device=DEV),*[torch.as_tensor(a,device=DEV,dtype=torch.long) for a in [i,j,k]])
            xx.append(features.cpu())
            yy.append(torch.tensor(y[i,j,k]/5200,dtype=torch.float32))
        if ix%20==0:print(time.ctime(),'features',level,ix,len(paths),flush=True)
    x=torch.cat(xx).to(DEV); y=torch.cat(yy).to(DEV)
    assert torch.isfinite(x).all() and torch.all(y>0)
    h=head().to(DEV)
    opt=torch.optim.AdamW(h.parameters(),lr=.002)
    for e in range(12):
        for ix in torch.randperm(len(y),device=DEV).split(512):
            loss=F.mse_loss(h(x[ix]).flatten(),y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        assert torch.isfinite(loss)
    out=checkpoint(level,human)
    if tag:out=out.parent/tag/out.name
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_suffix('.partial')
    torch.save(dict(params=h.cpu().state_dict(),level=level,human=human,n=len(y),files=[p.name for p in paths],
                    frozen_sha=digest((OUT/'human_weights' if human else WT)/(level+'.pt')),seed=20261221,
                    epochs=12,batch=512,lr=.002,target='ron hand points before ura, honba and pao'),temp)
    temp.replace(out)
    print(time.ctime(),'trained',out.name,'positive labels',len(y),flush=True)

@torch.no_grad()
def infer(model,h,obs,mask,details=False):
    x=hidden(model,torch.as_tensor(obs,dtype=torch.float32,device=DEV))
    p=model.ron_head(x).sigmoid()
    i,k=np.nonzero(mask[:,:37])
    v=np.zeros((len(obs),3,37),dtype='f')
    if h is not None and len(i):
        i=np.repeat(i,3);k=np.repeat(k,3);j=np.tile(np.arange(3),len(i)//3)
        f=feat(x,p,torch.as_tensor(extra(obs),device=DEV),*[torch.as_tensor(a,device=DEV,dtype=torch.long) for a in [i,j,k]])
        v[i,j,k]=(5200*h(f)).flatten().cpu().numpy()
    p=p.cpu().numpy()[:,:,BASE]
    if not details:return p,v
    g=model.global_proj(torch.cat([x.mean(-1),x.amax(-1)],1))
    return dict(ron=p,payment=v,tenpai=model.tenpai_head(g).sigmoid().cpu().numpy(),
                waits=model.wait_head(x).sigmoid().cpu().numpy(),any_ron=model.any_ron_head(x).squeeze(1).sigmoid().cpu().numpy())

def holdout(paths,human=False):
    models={name:(reader(name,human),load_head(name,human)) for name in LEVELS}
    dst=OUT/('human_predictions' if human else 'ai_predictions')
    dst.mkdir(exist_ok=True)
    for path in paths:
        target=dst/path.name
        if target.exists():continue
        with np.load(path) as z:
            data={k:z[k] for k in z.files if k!='obs'}
            o=z['obs'].astype('f')
        data.update(riichi=opp_riichi_from_obs(o),open_count=opp_open_count_from_obs(o),safe=genbutsu_from_obs(o),
                    old_pay=estimate_opponent_losses(o))
        for name,(model,h) in models.items():
            segments=[infer(model,h,o[i:i+256],data['mask'][i:i+256],True) for i in range(0,len(o),256)]
            for key in segments[0]:data[name+'_'+key]=np.concatenate([s[key] for s in segments])
        assert all(np.isfinite(a).all() for a in data.values() if np.issubdtype(a.dtype,np.number))
        with target.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,**data)
        target.with_suffix('.partial').replace(target)
        print(time.ctime(),'predicted',path.name,len(o),flush=True)
def inputs(name,wait):
    p=OUT/'samples'/name
    t=time.monotonic()
    while wait and not (p/'done.json').exists():
        if time.monotonic()-t>14000:raise RuntimeError('sample generation timed out')
        time.sleep(8)
    info=read(p/'done.json')
    files=[p/f'{i:05d}.npz' for i in range(info['lo'],info['hi'],info['step'])]
    assert all(f.is_file() for f in files)
    return files

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--human',action='store_true')
    ap.add_argument('--wait',action='store_true')
    ap.add_argument('--pilot',type=int,default=0)
    a=ap.parse_args()
    boot()
    name='human_train' if a.human else 'train'
    if a.pilot:
        paths=sorted((OUT/'samples'/name).glob('*.npz'))[:a.pilot]
        for level in LEVELS:fit(level,paths,a.human,'pilot')
    else:
        paths=inputs(name,a.wait)
        for level in LEVELS:
            if not checkpoint(level,a.human).exists():fit(level,paths,a.human)
        holdout(inputs('human_holdout' if a.human else 'probe',a.wait),a.human)
