"""One bounded fresh-wall check. On node-a place beside v6_transfer inside explanation/.
Run python -Bu run_order.py. Existing completed blocks are never overwritten.
"""
import os, itertools, sys, time, socket, hashlib, subprocess, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PAIR = ['Clone_Furo', 'm582500']
TRIOS = [['pi0','Clone_Menzen','MortalC'], ['pi0','rl_v1','saint3']]
ORDERS = list(itertools.permutations(range(3)))
SEED, KEY = 2612174300, 0x56374F52
N, BATCH, WORKERS = 24, 25, 8
# 600 independent wall keys. 4 rotations x 2 focal policies x 2 trios.
# Primary directed test: rank gain for Furo > 0 on trio 1 AND < 0 on trio 2.
# No interim outcome looks or expansion based on significance.
def task(k):
    order = ORDERS[k//4]
    return [[f]+[t[j] for j in order] for t in TRIOS for f in PAIR]

def worker(slot):
    import fcntl
    backend = HERE.parent/'v6_transfer'
    sys.path.insert(0,str(backend))
    os.chdir(backend)
    assert hashlib.sha256((backend/'arena.py').read_bytes()).hexdigest()=='ec6d0b5d022375629b4098a6b47178c61c883094995a3648039f354b40a2fe1c'
    import arena
    gpu = slot%2
    arena.setup(gpu,'fast')
    started = time.monotonic()
    for k in range(slot,N,WORKERS):
        dest=HERE/f'b{k:02}.npz'
        if dest.exists(): continue
        if (HERE/'stop').exists(): return
        with (HERE/f'b{k:02}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            if dest.exists(): continue
            lineups=task(k)
            scores,ranks=[],[]
            for row in lineups:
                sc,rk=arena.play(row,SEED+k*BATCH,BATCH,KEY)
                ranks.append(rk)
                scores.append(sc)
            with tempfile.NamedTemporaryFile(dir=HERE,delete=False) as f:
                np.savez_compressed(f,ranks=ranks,scores=scores,names=lineups,gpu=gpu,seed=SEED+k*BATCH,key=KEY)
            os.replace(f.name,dest)
            print('complete',k,round(time.monotonic()-started,1),flush=True)

def pack():
    blocks = []
    for k in range(N):
        with np.load(HERE/f'b{k:02}.npz',allow_pickle=False) as f:
            assert int(f['seed'])==SEED+k*BATCH and int(f['key'])==KEY
            assert f['names'].tolist()==task(k)
            blocks.append({key:f[key] for key in f.files})
    np.savez_compressed(HERE/'fresh.npz',**{key:np.stack([b[key] for b in blocks]) for key in blocks[0]})

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='pack':
        pack()
    elif len(sys.argv)>1:
        worker(int(sys.argv[1]))
    else:
        import fcntl
        assert socket.gethostname()=='AlenAI'
        guard=(HERE/'run.lock').open('a')
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.nice(6)
        os.environ.update(CUDA_VISIBLE_DEVICES='GPU-a0582f11-2d31-4b90-be4a-7ecc1b0bb2fd,GPU-929adc02-05df-dba4-a16c-d4e740a5f3a9',
            MJ_GRAPH_FIXED_BATCH='32',MJ_OVERLAP_GRAPH_INPUT='1',MJ_HAND_ANALYSIS_CACHE='65536',
            MJ_INFERENCE_TRANSFER_DTYPE='bf16', MJ_GPU_SP_LIBRARY='auto',RAYON_NUM_THREADS='2',
            OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        procs=[]
        for slot in range(WORKERS):
            with (HERE/f'run{slot}.log').open('a') as out:
                procs.append(subprocess.Popen([sys.executable,'-Bu',str(HERE/'run_order.py'),str(slot)],
                      stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT))
        print('workers',[p.pid for p in procs],flush=True)
        codes=[p.wait() for p in procs]
        print('worker exits',codes,flush=True)
        if any(codes): sys.exit(1)
        if not (HERE/'stop').exists():
            pack()
            print('completed 9600 games',flush=True)
