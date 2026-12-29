"""One greedy inference worker. Each job checks its input, respects the shared-node guard,
and writes only a new, complete checkpoint using an advisory lock and atomic replacement."""
import time, json, fcntl, tempfile, sys
from settings8 import HERE,NODE,setup,os,sha
from layout8 import POL,OPP,T,NG,KEY,WIDTH,seed0,valid,matchup,order,device
import numpy as np

def main():
    tag,threads,gpu,slot,until=sys.argv[1:]
    gpu=int(gpu); until=float(until)
    guard=HERE/'logs'
    data=HERE/'parts'
    def stop():
        return time.time()>until or (guard/(tag+'.stop')).exists() or (guard/'stop').exists()
    def paused():
        heartbeat=guard/(tag+'.heartbeat')
        return ((guard/(tag+f'.{gpu}.hold')).exists()
                or not heartbeat.exists() or time.time()-heartbeat.stat().st_mtime>90)
    if stop():return
    a=setup(int(threads),gpu)
    jobfile=guard/(tag+'.json')
    info=json.loads(jobfile.read_text())
    pilot=json.loads((HERE/f'pilot{NODE}_{gpu}.json').read_text())
    assert str(a.torch.__version__)==pilot['torch'] and sha(a.libriichi.__file__)==pilot['simulator']
    assert sha(sys.modules['mjselfplay.evaluate'].__file__)==pilot['engine']
    for k in (*POL,*OPP):
        assert sha(a.specs[k].split(':',1)[1])==pilot['weights'][k]
    groups=info['groups'][str(gpu)]
    assert len(groups)==len(set(groups)) and all(0<=k<NG for k in groups)
    finished=0
    for g in groups:
        for j in range(6):
            i=g*6+j
            folder=data/f'{i:03}'
            folder.mkdir(exist_ok=True,parents=True)
            for cell in order(i):
                dest=folder/f'{cell:02}.npz'
                if dest.exists():continue
                while paused() and not stop():
                    time.sleep(5)
                    if not (guard/(tag+'.heartbeat')).exists() or time.time()-(guard/(tag+'.heartbeat')).stat().st_mtime>150: return
                if stop():return
                with dest.with_suffix('.lock').open('a') as lock:
                    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError: continue
                    if dest.exists():continue
                    now=time.time()
                    lineup=matchup(i,cell)
                    scores,ranks=a.play(lineup,seed0(i),WIDTH,KEY)
                    valid(scores,ranks)
                    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as fp:
                        np.savez_compressed(fp,scores=scores,ranks=ranks,players=lineup,seed=seed0(i),key=KEY,
                            node=NODE,gpu=gpu,t0=now,t1=time.time(),tag=tag,slot=slot)
                    os.replace(fp.name,dest)
                    finished+=1
                    print(time.strftime('%FT%T',time.gmtime()),g,i,int(cell),finished,round(time.time()-now,2),
                          int(a.torch.cuda.max_memory_reserved()/2**20),flush=True)
    print('End',finished,flush=True)
if __name__=='__main__':main()
