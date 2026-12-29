"""Status snapshot with no access to other users' jobs."""
import sys,json,time,subprocess,socket,os
from pathlib import Path
from collections import Counter
from jobs import HERE,transfer,target
shared=socket.gethostname()=='alen-computer-2nd'
def report():
    files=list((HERE/'parts').glob('*/*/*.npz'))
    expected=list(target(0,15)) if shared else list(transfer())+list(target(15,32))
    found={p.relative_to(HERE/'parts').with_suffix('').as_posix() for p in files}
    extra=found-{key for key,*_ in expected}
    dates=sorted(p.stat().st_mtime for p in files)
    now=time.time()
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,temperature.gpu,power.draw,memory.used','--format=csv,noheader,nounits'],text=True)
    gpus=[[float(v) for v in row.split(',')] for row in gpus.splitlines()]
    logs=HERE/'logs'
    errors=[p.name for mask in ['finish*','cool70*','steady70*','sp25*','plus*','boost*','tailq*','extra_*'] for p in logs.glob(mask+'.log') if 'Traceback' in p.read_text()]
    groups=Counter(p.parts[-3] for p in files)
    return dict(utc=time.strftime('%H:%M:%S',time.gmtime(now)),games=len(files)*100,planned=len(expected)*100,
        groups=dict(groups),unexpected=len(extra),latest_s=round(now-dates[-1]),
        games_s=[round(sum(t>now-window for t in dates)*100/window,2) for window in [300,900,1800]],
        gpus=gpus,load=round(os.getloadavg()[0],2),errors=errors)
if __name__=='__main__': print(json.dumps(report(),separators=(',',':')))
