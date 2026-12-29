"""Continue the two successful throughput probes on the private node."""
import sys,socket,os,time,subprocess
from pathlib import Path
assert socket.gethostname()=='AlenAI'
os.chdir(Path(__file__).resolve().parent)
os.environ['RAYON_NUM_THREADS']='2'
assert os.environ.get('MJ_GPU_SP_LIBRARY')=='auto'
def finished(i):
    txt=Path(f'logs/extra_{i}.log').read_text()
    return '\nend ' in txt or 'Traceback' in txt
stop=time.monotonic()+700
while time.monotonic()<stop and not all(finished(i) for i in [0,1]):
    time.sleep(5)
assert all(finished(i) for i in [0,1])
workers=[]
for i in range(2):
    with open(f'logs/plus_{i}.log','a') as f:
        p=subprocess.Popen([sys.executable,'-Bu','worker.py','--gpu',str(i),'--slot',str(i),
                            '--slots','2','--group','plus','--transfer'],stdout=f,stderr=subprocess.STDOUT)
        print(i,p.pid,flush=True)
        workers.append(p)
print('exit codes',[p.wait() for p in workers])
