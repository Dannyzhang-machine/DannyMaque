"""Run groups as a single session. Terminate at block boundaries via logs/<tag>.stop."""
from pathlib import Path
import os,sys,time,subprocess,fcntl,socket,json,hashlib
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
shared=socket.gethostname()=='alen-computer-2nd'
assert shared or socket.gethostname()=='AlenAI'
group,slots,threads=sys.argv[1:4]
slots,threads=int(slots),int(threads)
if shared:
    os.sched_setaffinity(0,set(range(3,14)))
    os.environ['CUDA_VISIBLE_DEVICES']='GPU-36e24ff0-3dd7-6d28-84cf-d69281d96e68'
    assert slots<=5 and slots*threads<=16
else:
    os.environ['CUDA_VISIBLE_DEVICES']='GPU-a0582f11-2d31-4b90-be4a-7ecc1b0bb2fd,GPU-929adc02-05df-dba4-a16c-d4e740a5f3a9'
os.environ.update(MJ_GRAPH_FIXED_BATCH='32',MJ_OVERLAP_GRAPH_INPUT='1',RAYON_NUM_THREADS=str(threads),
                  OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
logs=HERE/'logs'
logs.mkdir(exist_ok=True)
lock=(logs/(group+'.lock')).open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (logs/f'{group}.stop').exists()
def start(slot):
    cmd=[sys.executable,'-Bu','worker.py','--group',group,'--slot',str(slot),'--slots',str(slots),
         '--gpu',str(0 if shared else (slot//2)%2),*sys.argv[4:]]
    with (logs/f'{group}_{slot}.log').open('a') as out:
        p=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    print(time.time(),slot,p.pid,flush=True)
    return p
with (logs/f'{group}.json').open('w') as f:
    json.dump(dict(start=time.time(),host=socket.gethostname(),pid=os.getpid(),command=sys.argv,
                   environment={k:v for k,v in os.environ.items() if k in ("MJ_GRAPH_FIXED_BATCH","MJ_OVERLAP_GRAPH_INPUT","MJ_GPU_SP_LIBRARY","MJ_INFERENCE_TRANSFER_DTYPE","MJ_HAND_ANALYSIS_CACHE","RAYON_NUM_THREADS")},
                   gpus=os.environ['CUDA_VISIBLE_DEVICES'],cpus=sorted(os.sched_getaffinity(0)),
                   python=sys.executable,sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}),f)
running={slot:start(slot) for slot in range(slots)}
tries=[0]*slots
fail=False
while running:
    time.sleep(3)
    for slot,p in list(running.items()):
        if p.poll() is None: continue
        del running[slot]
        print('exit',slot,p.returncode,time.time(),flush=True)
        if p.returncode and not (logs/f'{group}.stop').exists():
            if tries[slot]<1:
                tries[slot]+=1
                running[slot]=start(slot)
            else: fail=True
print('done',time.time(),flush=True)
sys.exit(int(fail))
