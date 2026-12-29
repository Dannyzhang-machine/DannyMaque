"""Settings shared by two lab hosts. No environment is modified outside this process."""
from pathlib import Path
import sys, os, subprocess, hashlib, socket, json
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'v6_transfer'
HOST=socket.gethostname()
SHARED=HOST=='alen-computer-2nd'
GPUS={25:['GPU-a0582f11-2d31-4b90-be4a-7ecc1b0bb2fd','GPU-929adc02-05df-dba4-a16c-d4e740a5f3a9'],
      70:['GPU-36e24ff0-3dd7-6d28-84cf-d69281d96e68']}
NODE=70 if SHARED else 25
def conf(threads):
    assert HOST in ('AlenAI','alen-computer-2nd')
    if SHARED:
        os.sched_setaffinity(0,set(range(3,14)))
    os.environ.update(CUDA_VISIBLE_DEVICES=','.join(GPUS[NODE]),
        MJ_GRAPH_FIXED_BATCH='32',MJ_OVERLAP_GRAPH_INPUT='1',MJ_HAND_ANALYSIS_CACHE='65536',
        MJ_INFERENCE_TRANSFER_DTYPE='bf16',MJ_GPU_SP_LIBRARY='auto',RAYON_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    os.chdir(PRE)
    sys.path.insert(0,str(PRE))
    assert sha(PRE/'arena.py')=='ec6d0b5d022375629b4098a6b47178c61c883094995a3648039f354b40a2fe1c'
    assert sha(PRE.parent/'v5_h_overnight/arena_h.py')=='d6d381b03a98206d3f9eca07481391ad1f363d3812440f2fec2ad5ec59118999'
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def device_stats():
    txt=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=12)
    rows=[x.split(', ') for x in txt.strip().splitlines()]
    return [[float(x) for x in next(a for a in rows if a[0]==g)[1:]] for g in GPUS[NODE]]
def setup(threads,gpu):
    conf(threads)
    if not SHARED: os.nice(5)
    import arena
    assert arena.setup(gpu,'fast')==SHARED
    return arena
