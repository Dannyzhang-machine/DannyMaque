"""Run a complete, isolated local continuation from iteration 286 on one GPU."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import torch

HERE=Path(__file__).resolve().parent
TRAIN=HERE.parents[1]
RL=TRAIN/"selfplay_v2_20261119"
sys.path[:0]=[str(RL),str(TRAIN/"selfplay/mjselfplay")]
import libriichi
from mjselfplay import train_rl
from mjselfplay.branch import Brancher
from device_branch import DeviceSim


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--module",type=Path,default=HERE/"__pycache__/nv_encoder/device.cubin")
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    cache=HERE/"__pycache__"
    ck=torch.load(cache/"resume286.pt",map_location="cpu",weights_only=False)
    assert ck["iteration"]==286
    ck["league"]["snapshots"]=[str(cache/Path(x).name) for x in ck["league"]["snapshots"]]
    assert all(Path(x).is_file() for x in ck["league"]["snapshots"])
    # This experiment uses the local card as logical GPU 0.
    ck["cuda_rng"]=ck["cuda_rng"][:1]
    torch.save(ck,out/"last.pt")
    del ck
    config=json.loads((RL/"configs/resume4080.json").read_text())
    for opp in config["league"]["opponents"]:
        if opp["name"]=="danny_bestpoint":
            opp["path"]=str(TRAIN.parent/"software/Model/checkpoint/model_bestpoint_danny.pth")
    config["rollout"]["play_devices"]="cuda:0"
    config["ppo"]["second_device"]=""
    config["critic"]["device"]="cuda:0"
    config["branch"].update(process_per_device=False,threads_per_device=1,jobs_per_call=args.batch,
                            max_seconds=86400,process_device_weights=[])
    (out/"experiment.json").write_text(json.dumps(config,indent=2))
    class MeasuredDeviceBrancher(Brancher):
        def __init__(self,*values,**kwargs):
            super().__init__(*values,**kwargs)
            for w in self.workers:
                w["sim"]=DeviceSim(args.module.resolve(),cache/"cargo/release/wall_shuffle.exe",capacity=args.batch)

        def _chunk(self,*values,**kwargs):
            before=time.perf_counter()
            result=super()._chunk(*values,**kwargs)
            info=values[-2]
            with (out/"chunks.jsonl").open("a") as f:
                print(json.dumps(dict(seconds=time.perf_counter()-before,utc=time.time(),
                                      completed=info["done"],jobs=info["jobs"],errors=info["errors"])),file=f)
            from mjselfplay import trace
            trace.current().heartbeat()
            return result

        def run(self,logs,specs,batch,selected,iteration,max_seconds=None):
            import numpy as np
            rows=selected["rows"]
            compact={k:batch[k][rows].detach().cpu() for k in ["game_ref","seat","kyoku","event_idx"]}
            games=set(compact["game_ref"].tolist())
            torch.save(dict(batch=compact,selected=dict(rows=np.arange(len(rows)),cand=selected["cand"]),
                            logs={i:(logs[i].text(),logs[i].learner_seats) for i in games},
                            specs=specs,iteration=iteration,branch_config=dict(self.cfg)),out/"full_workload.pt")
            result=super().run(logs,specs,batch,selected,iteration,max_seconds)
            if result["done"]!=len(selected["rows"]) or result["errors"]:
                raise RuntimeError(f'incomplete GPU workload: {result["done"]}/{len(selected["rows"])}')
            return result
    train_rl.Brancher=MeasuredDeviceBrancher
    train_rl.main(["--config",str(out/"experiment.json"),"--out-dir",str(out),"--resume","--max-iters","1"])
    record=json.loads((out/"metrics.jsonl").read_text().splitlines()[-1])
    assert record["iteration"]==287 and record["branch"]["done"]==4096 and not record["branch"]["errors"]
    print(f'complete round {record["sec_total"]:.2f}s',flush=True)


if __name__=="__main__":main()
