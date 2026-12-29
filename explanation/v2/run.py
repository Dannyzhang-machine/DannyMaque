"""Restartable experiment DAG, started and preempted as one session by queue_guard."""
import argparse
import datetime
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time

from settings import (AI, AI_MODEL, FIX, HERE, HIST, HUMAN_MODELS, HUMANS, OUT, ROOT,
                      SEED, SPECS, archive, read, write)

STAGES=["A2","C1","C2","C3_pilot","A1","C3","D1","D2"]
TITLES={"A2":"Reader calibration","C1":"Style recognition","C2":"Cross-player choices",
        "C3_pilot":"Risk-scale pilot","A1":"Human and policy discards","C3":"Risk adjustment",
        "D1":"Directed matchups","D2":"Game comparison"}


def time_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def verify_inputs():
    models={**SPECS,"human_L1":str(HUMAN_MODELS/"L1.pt"),"ai_L1":str(AI_MODEL),
            **{f"human_L2_{h}":str(HUMAN_MODELS/f"L2_{h}.pt") for h in HUMANS}}
    paths=[Path(spec.split(":",1)[-1]) for spec in models.values() if spec!="random"]
    paths.extend([archive(y) for y in (2024,2025,2026)])
    paths.extend([HIST/"human_profile.json",HERE/"inputs/human_data/index.json",AI/"ai_data/index.json",
                  ROOT/"training/selfplay_v2_20261119/mjselfplay/libriichi.so"])
    for name in ("L0","L0_bag"):
        models["human_"+name]=str(HUMAN_MODELS/(name+".pt"))
        models["ai_"+name]=str(FIX/"ai_models"/(name+".pt"))
    models.update(M582500=str(ROOT/"models/baselines/mortal_community/mortal_582500.pth"),
                  mortal_298k=str(ROOT/"models/baselines/mortal_298k/mortal_298k.pth"))
    paths.extend([HERE/p for p in ("arena.py","human.py","replay_extract.py","report.py","calibration.py","census.py","smoke.py")])
    missing=[str(p) for p in paths if not p.is_file() or p.stat().st_size==0]
    pkg=[p for p in ("torch","scipy","numpy","matplotlib","zstandard") if importlib.util.find_spec(p) is None]
    if missing or pkg:
        raise FileNotFoundError((missing,pkg))
    counts={}
    for name,folder in [("human",HERE/"inputs/human_data"),("ai",AI/"ai_data")]:
        data=read(folder/"index.json")
        needed=[r for r in data if r["split"] in ("valid","test")]
        for r in needed:
            f=folder/r["file"]
            if not f.is_file() or not f.stat().st_size:
                raise FileNotFoundError(f)
        counts[name]={s:sum(r["split"]==s for r in needed) for s in ("valid","test")}
        if not all(counts[name].values()):
            raise ValueError(("empty split",name))
    write(HERE/"models.json",models)
    return counts


def plan():
    jobs={}
    def add(name,args,cpu=1,gpu=None,after=(),rayon=1):
        jobs[name]=dict(command=args,cpu=cpu,gpu=gpu,after=list(after),rayon=rayon)
    add("smoke",["smoke.py"],cpu=2,gpu=0,rayon=2)
    add("profiles",["census.py","--workers","7"],cpu=7)
    for gpu,kind in enumerate(["human","ai"]):
        add("cal_"+kind,["calibration.py",kind],cpu=2,gpu=gpu,after=["smoke"])
    add("A2_report",["report.py","A2"],after=["cal_human","cal_ai"])
    for gpu in (0,1):
        add(f"pilot_{gpu}",["arena.py","C3_pilot","--shard",str(gpu),"--shards","2"],
            cpu=3,gpu=gpu,after=["smoke"],rayon=3)
    add("pilot_scale",["arena.py","pick_scale"],cpu=3,gpu=0,after=["pilot_0","pilot_1"],rayon=3)
    for stage in ("C2","A1"):
        for gpu in (0,1):
            deps=["profiles","smoke"] if stage=="C2" else ["C2_report"]
            add(f"{stage}_{gpu}",["human.py",stage,"--worker",str(gpu),"--shards","2","--cpus","4"],
                cpu=5,gpu=gpu,after=deps)
        add(stage+"_report",["report.py",stage],after=[stage+"_0",stage+"_1"])
    # Let D1 start on one GPU while C3 starts on the other. Workers fill gaps
    # on the opposite card as capacity permits, retaining each complete block.
    for stage,gpu in [("C3",0),("D1",1),("C3",1),("D1",0)]:
        deps=["pilot_scale"] if stage=="C3" or gpu==0 else ["smoke"]
        add(f"{stage}_{gpu}",["arena.py",stage,"--shard",str(gpu),"--shards","2"],
            cpu=3,gpu=gpu,after=deps,rayon=3)
    for stage in ("D1","C3"):
        add(stage+"_report",["report.py",stage],after=[stage+"_0",stage+"_1"])
    add("D2_report",["report.py","D2"],after=["D1_report"])
    return jobs


def index():
    rows=["# 2026-11-29 experiments","",
          "queue_status.json records queue ownership. progress.json records completed jobs and current workers.",
          "Raw common-wall blocks and prediction aggregates are kept in the task folders.","",
          "| Experiment | Task | Result |","|---|---|---|"]
    for stage in STAGES:
        folder=OUT/stage
        if (folder/"summary.json").exists():
            rows.append(f"| {stage} | {TITLES[stage]} | [summary]({stage}/summary.json) |")
        else:
            rows.append(f"| {stage} | {TITLES[stage]} | pending |")
    tmp=OUT/"README.md.tmp"
    tmp.write_text("\n".join(rows)+"\n",encoding="utf8");tmp.replace(OUT/"README.md")


def main():
    os.umask(0o077)
    jobs=plan()
    counts=verify_inputs()
    write(OUT/"manifest.json",dict(seed_start=SEED,bootstrap=10000,inputs=counts,jobs=jobs,
          python=sys.executable,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")},
          games={"C3_pilot_initial":2600,"C3_pilot_extra_max":1200,"C3_it240":84000,"C3_saint3":14000,"D1":80000},
          seat_rotations=4,resume="Completed blocks and stage markers are atomic.",
          calculation="No new B experiments. Reused comparisons remain in explanation/runs."))
    state=OUT/"jobs";state.mkdir(parents=True,exist_ok=True)
    done={k for k in jobs if (state/(k+".done.json")).is_file()}
    running={}; attempts={};retry={};failed={}
    index()
    while len(done)<len(jobs):
        for k,(p,stream,started) in list(running.items()):
            code=p.poll()
            if code is None:continue
            stream.close();del running[k]
            if code==0:
                write(state/(k+".done.json"),dict(completed=time_now(),elapsed=time.time()-started))
                done.add(k);index()
            else:
                attempts[k]=attempts.get(k,0)+1
                if attempts[k]>=3:
                    failed[k]=code
                retry[k]=time.monotonic()+30*attempts[k]
                write(state/(k+".last_error.json"),dict(utc=time_now(),exit=code,attempts=attempts[k]))
                print("failed",k,code,"see",state/(k+".log"),flush=True)
        cpu=sum(jobs[k]["cpu"] for k in running)
        devices={g:sum(jobs[k]["gpu"]==g for k in running) for g in (0,1)}
        # Reserve one slot per card for human replay once C2/A1 is ready.
        for k,j in jobs.items():
            if k in done or k in running or k in failed or not set(j["after"])<=done:
                continue
            if time.monotonic()<retry.get(k,0):continue
            gpu=j["gpu"]
            if cpu+j["cpu"]>len(os.sched_getaffinity(0)) or (gpu is not None and devices[gpu]>=2):
                continue
            if k in ("C3_0","C3_1","D1_0","D1_1") and "A1_report" not in done and any(
                    other.startswith(("D1_","C3_")) and jobs[other]["gpu"]==gpu for other in running):
                continue
            env={**os.environ,"RAYON_NUM_THREADS":str(j["rayon"]),"MJ_GRAPH_FIXED_BATCH":"32",
                 "CUDA_VISIBLE_DEVICES":str(gpu) if gpu is not None else ""}
            if attempts.get(k,0):
                env.update(MJ_NO_CUDA_GRAPH="1",MJ_GRAPH_FIXED_BATCH="16")
            stream=(state/(k+".log")).open("a")
            cmd=[sys.executable,str(HERE/j["command"][0]),*j["command"][1:]]
            print("start",time_now(),k,cmd,flush=True)
            p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            running[k]=(p,stream,time.time());cpu+=j["cpu"]
            if gpu is not None:devices[gpu]+=1
        write(OUT/"progress.json",dict(utc=time_now(),done=sorted(done),active={k:p.pid for k,(p,_,_) in running.items()},
                                       failures=failed,waiting=[k for k in jobs if k not in done and k not in running]))
        if not running and failed and all(k in done or k in failed or not set(j["after"])<=done for k,j in jobs.items()):
            raise RuntimeError(f"Unrecovered jobs: {failed}")
        if len(done)<len(jobs):time.sleep(5)
    for stage in STAGES:
        if not (OUT/stage/"summary.json").is_file():raise FileNotFoundError(stage)
    index();write(OUT/"complete.json",dict(completed_utc=time_now(),tasks=STAGES))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true");args=parser.parse_args()
    if args.check:
        print(verify_inputs())
        print(len(plan()),"jobs")
        index()
    else:
        main()
