"""Reassign the remaining fresh-wall stripes on the private node after the two helper slots finish."""
import sys,socket,os,time,subprocess
from pathlib import Path
assert socket.gethostname()=='AlenAI'
os.chdir(Path(__file__).resolve().parent)
os.environ['RAYON_NUM_THREADS']='2'
assert os.environ.get('MJ_GPU_SP_LIBRARY')=='auto'
def released(i):
    p=Path(f'logs/plus_{i}.log')
    if not p.is_file(): return False
    text=p.read_text()
    return '\nend ' in text or 'Traceback' in text
stop=time.monotonic()+4*3600
while time.monotonic()<stop and not all(released(i) for i in [0,1]):
    time.sleep(10)
assert all(released(i) for i in [0,1])
procs=[]
for i in range(2):
    # Triple of whole stripes is disjoint from both main queues.
    with open(f'logs/tailq_{i}.log','a') as f:
        p=subprocess.Popen([sys.executable,'-Bu','worker.py','--gpu',str(i),'--slot',str(i),
                            '--slots','2','--group','tailq','--from-q','17','--to-q','20'],stdout=f,stderr=subprocess.STDOUT)
        print(i,p.pid,flush=True)
        procs.append(p)
print('exit codes',[p.wait() for p in procs])
