"""Transfer experiments. No training, no changes to checkpoints or earlier results."""
from pathlib import Path
import sys, os, time, argparse, hashlib, json, socket, tempfile, fcntl
from functools import lru_cache
import numpy as np
HERE=Path(__file__).resolve().parent
EX=HERE.parent
H=EX/'v5_h_overnight'
sys.path.insert(0,str(H))
import arena_h as backend
from arena_h import torch,libriichi,make_engine

A,B='it240','rl_v1'
Q,P='q_g1a','pi0'
F='Clone_Furo'
others=[n for n in backend.STRONG10 if n not in (P,F)]
lines=backend.load_lineups(H/'lineups.json')
qfile=EX/'v3_rules/results/G1a/attack_furo_from_pi0/training/snapshots/it00150.pt'
if not qfile.exists(): qfile=HERE/'q_g1a.pt'
QSHA='e1c6c992b0169f249b952e615a96136733605f2de971d809534ee8042a1e7ac8'
specs=backend.resolve_specs(Q,str(qfile))
SEED=backend.SEED
NEW=2612140000
NEW_KEY=0x56365452
device=torch.device('cuda:0')
fast=True

@lru_cache(maxsize=12)
def engine(name):
    if name==Q:
        assert hashlib.sha256(qfile.read_bytes()).hexdigest()==QSHA
    e=make_engine(specs[name],device,name)
    if fast:
        assert e.temperature==0 and e.epsilon==0
        if hasattr(e,'fp32_guard_margin'): e.fp32_guard_margin=0.
        e.branch_actions_only=True
    return e

def play(names,seed,count,key):
    models=[engine(n) for n in dict.fromkeys(names)]
    order=list(dict.fromkeys(names))
    layout=[order.index(n) for n in names]
    seats=[layout[-r:]+layout[:-r] for r in range(4)]*count
    pairs=[(s,key) for s in range(seed,seed+count) for _ in range(4)]
    result=libriichi.arena.Table(disable_progress_bar=True).play(models,seats,pairs)
    assert len(result)==4*count
    sc=np.array([v[0] for v in result],dtype=np.int32).reshape(count,4,4)
    rk=np.array([list(v[1]) for v in result],dtype=np.int8).reshape(count,4,4)
    assert (sc.sum(2)==100000).all() and (np.sort(rk,2)==np.arange(4)).all()
    assert (np.diff(np.take_along_axis(sc,np.argsort(rk,axis=2),axis=2),axis=2)<=0).all()
    return sc,rk

def check(shared):
    if shared:
        ck=next((EX/'v3_rules/results/G1b').rglob('it00150.pt'))
        specs['q_g1b']='policy:'+str(ck)
        refs=[(H/'results/H3b_q_g1b/parts/q_g1b__Clone_Furo/0000.npz',['q_g1b']+[F]*3)]
    else:
        refs=[(EX/'v4_final/results/F2/parts/L04/0000.npz',lines[4]),
              (H/'results/H3a_q_g1a/parts/q_g1a__Clone_Furo/0000.npz',[Q]+[F]*3)]
    passed=True
    for path,names in refs:
        with np.load(path) as z:
            t=time.time()
            sc,rk=play(names,SEED,25,backend.KEY)
            mask=(sc==z['scores']).all(2)&(rk==z['ranks']).all(2)
            print('reference',names,'matched',mask.sum(),'of',mask.size,'seconds',time.time()-t,flush=True)
            passed &= bool(mask.all())
    assert passed

def setup(gpu,mode):
    global device,fast
    fast=mode=='fast'
    shared=(socket.gethostname()=='alen-computer-2nd')
    if shared:
        assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-36e24ff0-3dd7-6d28-84cf-d69281d96e68'
        assert not (set(os.sched_getaffinity(0)) & {0,1,2})
        assert gpu==0
        os.nice(8)
    torch.set_num_threads(1)
    device=torch.device('cuda',gpu)
    torch.cuda.set_device(device)
    print(socket.gethostname(),os.getpid(),os.sched_getaffinity(0),os.nice(0),device,torch.cuda.get_device_name(device),
          os.environ.get('MJ_GRAPH_FIXED_BATCH'),mode,libriichi.__file__,flush=True)
    return shared

def benchmark(gpu,mode,reps,kind):
    shared=setup(gpu,mode)
    if kind=='verify':
        check(shared)
        return
    names=[Q,F,F,F] if kind=='q' else lines[4]
    for k in range(reps):
        t=time.time()
        sc,rk=play(names,SEED,25,backend.KEY)
        print('pilot',k,hashlib.sha256(sc.tobytes()+rk.tobytes()).hexdigest()[:16],time.time()-t,
              torch.cuda.max_memory_reserved()//2**20,time.time(),flush=True)

if __name__=='__main__':
    benchmark(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
