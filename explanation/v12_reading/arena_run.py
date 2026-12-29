"""Paired wall blocks for A. Store raw matches only, resume at complete batches."""
import os, sys, time, json, itertools, argparse, hashlib, importlib.util, platform
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
EX=BASE/'explanation'
OUT=EX/'runs/a_20261221'
WT=OUT/'weights'
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('RAYON_NUM_THREADS','7')
if not (BASE/'training/selfplay_v2_20261119').exists():
    sys.path.insert(0,str(BASE/'training/selfplay'))
sys.path.insert(0,str(EX))
if os.environ.get('A_NATIVE'):
    spec=importlib.util.spec_from_file_location('libriichi',os.environ['A_NATIVE'])
    l=importlib.util.module_from_spec(spec)
    sys.modules['libriichi']=l
    spec.loader.exec_module(l)
from common import load_libriichi,save,read,stable
import numpy as np, torch
from tables import engines,KEY
DEV='cuda:0'
def first(*paths):
    return next(str(BASE/p) for p in paths if (BASE/p).is_file())
MODELS={
    'DQN':'mortal:'+first('models/baselines/mortal_community/mortal_582500.pth'),
    'S42':'mortal:'+first('models/baselines/mortal_s42/s42-inference.pth'),
    'Deep':'mortal:'+first('models/baselines/danny_bestpoint/model_bestpoint_danny.pth','software/Model/checkpoint/model_bestpoint_danny.pth'),
    'pi0':'policy:'+first('models/policy/pi0_bc_20261016.pt'),
    'top':'policy:'+first('models/policy/rl_it240_20261124.pt','models/policy/it240.pt')}
OPP=list(itertools.permutations(['DQN','S42','Deep']))
START={'bench':610000000,'train':611000000,'valid':612000000,'probe':613000000,'grid':614000000,'test':615000000,'check':616000000}
def arrangement(i):
    return list(OPP[i%6])
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def boot():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    print(time.ctime(),torch.cuda.get_device_name(0),load_libriichi().__file__,flush=True)
def run(a):
    boot()
    spec=a.arm.split(':')[0]
    pool=['DQN','S42','Deep',spec if spec in MODELS else 'pi0']
    paths={k:MODELS[k] for k in pool}
    bots=engines(paths,DEV)
    folder=OUT/a.stage/a.arm.replace(':','_')
    folder.mkdir(parents=True,exist_ok=True)
    logdir=folder/'games'
    if a.logs:logdir.mkdir(exist_ok=True)
    if spec not in MODELS:
        from evaluate_a import make_reader
        bots[spec]=make_reader(a.arm,bots['pi0'],DEV)
    names=list(bots)
    lib=load_libriichi()
    table=lib.arena.Table(log_dir=str(logdir) if a.logs else None)
    config=dict(arm=a.arm,stage=a.stage,seed0=START[a.stage],key=KEY,order=OPP,
        model_sha={k:digest(v.split(':',1)[1]) for k,v in paths.items()},logs=a.logs,
        code=digest(__file__),native=digest(lib.__file__),torch=str(torch.__version__),
        platform=platform.platform(),extra=getattr(bots[spec],'manifest',{}))
    mp=folder/'config.json'
    if mp.exists() and read(mp)!=json.loads(json.dumps(config)):raise ValueError('Config mismatch '+str(mp))
    if not mp.exists():save(mp,config)
    begin=time.monotonic()
    count=0
    for lo in range(a.start,a.stop,a.batch):
        hi=min(a.stop,lo+a.batch)
        path=folder/f'{lo:05d}-{hi:05d}.json'
        if path.exists():
            if len(read(path))!=4*(hi-lo):raise ValueError(path)
            continue
        lineups=[];seeds=[];rows=[];logs=[]
        for i in range(lo,hi):
            seed=START[a.stage]+i
            roles=[spec]+arrangement(i)
            for rot in range(4):
                lineup=roles[rot:]+roles[:rot]
                lineups.append([names.index(x) for x in lineup])
                seeds.append((seed,KEY))
                logs.append(f'{seed}_{rot}.json.gz')
                rows.append(dict(seed=seed,rotation=rot,seat=(-rot)%4,seats=lineup))
        t=time.monotonic()
        scores=table.play_with_stats(list(bots.values()),lineups,seeds,logs if a.logs else None)
        assert len(rows)==len(scores)
        for row,(points,ranks,kyokus,draws,stats) in zip(rows,scores):
            assert sorted(ranks)==list(range(4)) and sum(points)==100000 and kyokus>0
            row.update(scores=list(points),ranks=list(ranks),kyokus=kyokus,draws=draws,stats=stats)
        save(path,rows)
        count+=len(rows)
        print(time.ctime(),a.stage,a.arm,lo,hi,'matches',len(rows),'sec',round(time.monotonic()-t,3),'rate',round(count/(time.monotonic()-begin),2),flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('stage',choices=START)
    arg.add_argument('arm')
    arg.add_argument('start',type=int)
    arg.add_argument('stop',type=int)
    arg.add_argument('--batch',type=int,default=48)
    arg.add_argument('--logs',action='store_true')
    run(arg.parse_args())
