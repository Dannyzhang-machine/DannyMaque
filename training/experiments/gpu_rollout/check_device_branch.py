"""Compare in-device continuations with the original engine on identical jobs."""
import argparse
import sys
from pathlib import Path
import time
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
TRAINING=HERE.parents[1]
sys.path[:0]=[str(TRAINING/"selfplay_v2_20261119"),str(TRAINING/"selfplay/mjselfplay")]
from libriichi.arena import KyokuSim
from device_branch import DeviceSim
from mjselfplay.branch import kyoku_lines
from mjselfplay.engines import PolicyEngine, MortalOpponent, load_policy


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--opponent",default="self")
    p.add_argument("--module",type=Path,default=None)
    p.add_argument("--cache",type=Path,default=HERE/"__pycache__")
    args=p.parse_args()
    cache=args.cache
    data=torch.load(cache/"fixture_286.pt",map_location="cpu",weights_only=False)
    seeds=np.load(cache/"mid286.npz")["seeds"]
    dev=torch.device("cuda:0")
    learner=PolicyEngine(load_policy(cache/"inference286.pt",dev),dev,temperature=0)
    engines=[learner]
    paths={"mortal_582500":"models/baselines/mortal_community/mortal_582500.pth",
           "danny_bestpoint":"software/Model/checkpoint/model_bestpoint_danny.pth"}
    if args.opponent in paths:
        engines.append(MortalOpponent(TRAINING.parent/paths[args.opponent],dev,temperature=0))
    elif args.opponent.startswith("snapshot:"):
        engines.append(PolicyEngine(load_policy(cache/(args.opponent.split(":")[1]+".pt"),dev),dev,temperature=0))
    jobs=[]
    for i,g in enumerate(data["batch"]["game_ref"].tolist()):
        if data["specs"][g].name!=args.opponent:continue
        log,seats=data["logs"][g]
        lines=kyoku_lines(log.splitlines(),int(data["batch"]["event_idx"][i]))
        for act in data["selected"]["cand"][i]:
            if act<0:continue
            jobs.append((lines,int(data["batch"]["seat"][i]),int(act),int(seeds[i]),
                         [0 if len(engines)==1 or s in seats else 1 for s in range(4)]))
        if len(jobs)>=args.jobs:break
    jobs=jobs[:args.jobs]
    ref=KyokuSim().run(engines,jobs)
    sim=DeviceSim(args.module or cache/"nv_encoder/device.cubin",cache/"cargo/release/wall_shuffle.exe")
    start=time.perf_counter()
    out=sim.run(engines,jobs)
    elapsed=time.perf_counter()-start
    assert ref==out,(ref,out)
    print(dict(jobs=len(jobs),seconds=elapsed,decisions=sum(r[-1] for r in ref),outputs=out[:2]),flush=True)


if __name__=="__main__":main()
