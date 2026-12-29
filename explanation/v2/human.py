import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import multiprocessing
from pathlib import Path
import zlib

import numpy as np
import torch

from settings import FIX, HIST, HUMAN_MODELS, HUMANS, OUT, SPECS, read, write
from census import IDX
from common import BASE, SP_EV_ROW, SP_MAX_EV_ROW, SP_REQ_START, SP_WIN_ROW, opp_riichi_from_obs
from mjselfplay.evaluate import make_engine
from predict import load_predictor
from reader import estimate_opponent_losses
from replay_extract import extract

# [observations, equal choice, EV pairs, human EV loss, policy EV loss, push, safer, equal risk]
def add_a1(acc, key, mask, group, confidence, flexible, chosen, human, riskdiff, losses, valid):
    for i,p in enumerate(key):
        exposure=int(group[i]); conf=int(confidence[i]); free=int(flexible[i])
        a=acc[(p,exposure,conf,free)]
        a[0]+=1;a[1]+=int(chosen[i]==human[i])
        if valid[i]:
            a[2]+=1; a[3:5]+=losses[i]
        a[5+int(1 if riskdiff[i]<-1e-8 else 2 if abs(riskdiff[i])<=1e-8 else 0)]+=1


@torch.inference_mode()
def a1(batch,model,predictor,device,acc):
    x,m,p,h,_,_=batch
    legal=m[:,:37]
    _,logp,_,_=model.react_batch(x,m,None)
    logits=np.where(legal,np.asarray(logp)[:,:37],-np.inf)
    chosen=logits.argmax(1); row=np.arange(len(x))
    conf=1/np.exp(logits-logits.max(1,keepdims=True)).sum(1)>=.6
    f=predictor.predict_probs(torch.as_tensor(x,device=device))
    tp=f["tenpai"].cpu().numpy().max(1)
    threat=opp_riichi_from_obs(x).any(1)
    group=np.where(threat | (tp>=.5),2,np.where(tp<.3,0,1))
    risk=f["any_ron"].cpu().numpy()
    diff=risk[row,BASE[h]]-risk[row,BASE[chosen]]
    ev=x[:,SP_EV_ROW,BASE]*x[:,SP_MAX_EV_ROW,0,None]*100000.
    best=np.where(legal,ev,-np.inf).max(1)
    forced=legal.sum(1)==1
    # A zeroed DP table (high shanten) or a missing off-shanten candidate
    # does not identify its EV. A singleton menu has exactly zero regret.
    available=x[:,SP_EV_ROW-34,BASE]>0
    valid=forced | ((best>0)&available[row,h]&available[row,chosen])
    losses=np.stack([best-ev[row,h],best-ev[row,chosen]],axis=1)
    losses[forced]=0
    add_a1(acc,p,m,group,conf,~forced,chosen,h,diff,losses,valid)


@torch.inference_mode()
def c2(batch,models,device,acc,cal):
    x,m,p,_,rel,truth=batch
    xt=torch.as_tensor(x,device=device)
    pred=models[0].predict_probs(xt)
    keep=pred["tenpai"].amax(1).cpu().numpy()>=.3
    if not keep.any():
        return
    ix=np.flatnonzero(keep)
    ref=pred["ron"].cpu().numpy()[ix]
    x,m,p,rel,truth=x[ix],m[ix],np.asarray(p)[ix],rel[ix],truth[ix]
    choices=m[:,:37];row=np.arange(len(x))
    losses=estimate_opponent_losses(x,cal.get("base_loss",5200.))
    scale=cal["risk_scale"]*np.asarray(cal["rank_multipliers"])[np.argmax(x[:,15:19,0],axis=1)]
    ev=x[:,SP_EV_ROW,BASE]*x[:,SP_MAX_EV_ROW,0,None]*100000.
    outs=x[:,SP_REQ_START:SP_REQ_START+34].sum(2)[:,BASE]
    offense=np.where((ev.max(1)>0)[:,None],ev,outs*cal.get("high_shanten_out_value",40.))
    offense=offense+1e-3*x[:,SP_WIN_ROW,BASE]+1e-5*(np.arange(37)<34)-1e-7*np.arange(37)
    safe,rule=[],[]
    common_risk=(ref*losses[:,:,None]).sum(1)
    for j,model in enumerate(models):
        rb=ref[row,rel] if j==0 else model.predict_probs(xt[ix])["ron"].cpu().numpy()[row,rel]
        combined=common_risk+(rb-ref[row,rel])*losses[row,rel,None]
        safe.append(np.where(choices,rb[:,BASE],np.inf).argmin(1))
        rule.append(np.where(choices,offense-scale[:,None]*combined[:,BASE],-np.inf).argmax(1))
    for k,target in enumerate(p):
        matched=1+HUMANS.index(target)
        for j,name in enumerate(["L1",*HUMANS]):
            a=acc[(target,name)]
            a[0]+=1
            for pos,decisions in [(1,safe),(4,rule)]:
                old,new=decisions[matched][k],decisions[j][k]
                a[pos]+=int(old!=new)
                a[pos+1]+=int(truth[k,BASE[new]])
                a[pos+2]+=int(truth[k,BASE[old]])


def packets(result):
    parts,m,p,h,rel,y,_=result
    for i,blob in enumerate(parts):
        x=np.frombuffer(zlib.decompress(blob),dtype=np.float32).reshape(-1,1012,34)
        sl=slice(i*32,i*32+len(x))
        yield x,m[sl],p[sl],h[sl],rel[sl],y[sl]


def combine(bags,mode):
    x,m,p,h,r,y=zip(*bags)
    return np.concatenate(x),np.concatenate(m),sum((list(a) for a in p),[]),np.concatenate(h),np.concatenate(r),np.concatenate(y)


def replay_jobs(mode):
    mapping=read(IDX/"player_ids.private.json")
    if mode=="C2":
        mapping={k:v for k,v in mapping.items() if v in HUMANS}
    years=(2026,) if mode=="C2" else (2024,2025)
    for year in years:
        for path in sorted(IDX.glob(f"{year}_*.npz")):
            with np.load(path) as d:
                ids=[mapping.get(k,"") for k in d["names"].tolist()]
                jobs=[]
                for ref,ss in zip(d["refs"],d["players"]):
                    ps=[ids[i] for i in ss]
                    if any(ps):
                        jobs.append((mode,year,*ref.tolist(),ps))
            for start in range(0,len(jobs),24):
                dest=OUT/mode/"parts"/f"{path.stem}_{start:03d}.json"
                yield dest,jobs[start:start+24]


def run(mode,worker,shards,cpus,device):
    import fcntl
    torch.set_num_threads(1)
    l1=load_predictor(HUMAN_MODELS/"L1.pt",device)[0]
    if mode=="C2":
        models=[l1,*(load_predictor(HUMAN_MODELS/f"L2_{p}.pt",device)[0] for p in HUMANS)]
        cal=read(FIX/"calib/reader_rank.json")
    else:
        policy=make_engine(SPECS["it240"],torch.device(device),"it240")
    count=0
    with ProcessPoolExecutor(cpus,mp_context=multiprocessing.get_context("spawn")) as pool:
        for job_id,(dest,jobs) in enumerate(replay_jobs(mode)):
            if job_id%shards!=worker or dest.is_file():
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if dest.is_file():
                    continue
                acc=defaultdict(lambda:np.zeros(8 if mode=="A1" else 7,np.float64))
                skipped=Counter();bags=[];n=0;per_game=[]
                # Limit decoded/future data to one small group; do not write full observations to disk.
                for ref,game in zip(jobs,pool.map(extract,jobs)):
                    skipped.update(game[-1])
                    local=defaultdict(lambda:np.zeros(7)) if mode=="C2" else acc
                    for pack in packets(game):
                        bags.append(pack);n+=len(pack[0])
                        if n>=160:
                            batch=combine(bags,mode)
                            if mode=="A1": a1(batch,policy,l1,device,acc)
                            else: c2(batch,models,device,local,cal)
                            bags=[];n=0
                    if mode=="C2":
                        if bags:
                            c2(combine(bags,mode),models,device,local,cal)
                            bags=[];n=0
                        for key,value in local.items():
                            acc[key]+=value
                        per_game.append(dict(offset=ref[2],rows=[[list(k),v.tolist()] for k,v in local.items()]))
                if bags:
                    batch=combine(bags,mode)
                    if mode=="A1": a1(batch,policy,l1,device,acc)
                    else: c2(batch,models,device,acc,cal)
                data=dict(games=len(jobs),skipped=dict(skipped),rows=[[list(k),v.tolist()] for k,v in acc.items()])
                if mode=="C2":data["game_blocks"]=per_game
                write(dest,data)
            count+=1
            if count==1 or count%25==0:
                print(mode,worker,"blocks",count,dest.name,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["A1","C2"])
    parser.add_argument("--worker",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--cpus",type=int,default=4)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    run(args.mode,args.worker,args.shards,args.cpus,args.device)
