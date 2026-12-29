"""Read completion markers only. No look at outcomes until the fixed design is complete."""
from settings8 import HERE,NODE,device_stats
from layout8 import NG,POL,T,WIDTH,device
from collections import Counter
import json,os,time
def snapshot():
    logs=HERE/'logs'
    paths=list((HERE/'parts').glob('???/??.npz'))
    by=Counter(int(p.parent.name)//6 for p in paths)
    now=time.time()
    mt=sorted(p.stat().st_mtime for p in paths)
    n=6*len(POL)*len(T)
    gpu=device_stats()
    tr={}
    for gid in range(len(gpu)):
        gs=[g for g in range(NG) if device(g)==(NODE,gid)]
        tr[str(gid)]=[sum(by[g] for g in gs),n*len(gs)]
    rate={k:round(4*WIDTH*sum(x>now-k for x in mt)/k,2) for k in [300,900,1800,3600]}
    t0=json.loads((logs/'main.json').read_text())['started']
    avg=4*WIDTH*len(mt)/max(1,now-t0)
    errs=[p.name for p in logs.glob('*.log') if 'Traceback' in p.read_text()]
    return dict(node=NODE,utc=time.strftime('%m/%d %H:%M:%S',time.gmtime(now)),gpu=gpu,
        load=round(os.getloadavg()[0],2),games=len(mt)*4*WIDTH,per_original_assignment=tr,
        complete_groups=sorted(g for g in by if by[g]==n),unfinished={g:by[g] for g in by if by[g]!=n},
        mean_games_sec=round(avg,3),games_sec=rate,age=int(now-mt[-1]) if mt else None,
        hold_or_stop=[p.name for p in logs.iterdir() if p.suffix in ('.stop','.hold')],errors=errs)
if __name__=='__main__':print(json.dumps(snapshot(),separators=(',',':')))
