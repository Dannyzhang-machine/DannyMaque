"""Guarded execution of the complete two-program design.
A lock, worker group and heartbeat are specific to one physical GPU.
"""
from axis_engine import *
import fcntl,subprocess,shutil,datetime as dt
from settings8 import GPUS
from validation_device import GPU,SIB
CUTOFF=dt.datetime(2026,12,18,9,5,tzinfo=dt.timezone.utc).timestamp()
ROOT=HERE/'axis'
def ids():
    return GPUS[25] if NODE==25 else [GPU,SIB]
def status():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.used,temperature.gpu,power.draw',
                   '--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()
    r={v[0]:list(map(float,v[1:])) for v in [q.split(', ') for q in lines]}
    return [r[g] for g in ids()]
def stop(tag):
    return time.time()>CUTOFF or (ROOT/(tag+'.stop')).exists() or (ROOT/'stop').exists()
def worker(tag,slot):
    cfg=json.loads((ROOT/(tag+'.json')).read_text())
    gid=cfg['gid']
    play=engines(gid,cfg['threads'])
    hb=ROOT/(tag+'.heartbeat')
    pause=ROOT/(tag+'.hold')
    for block in cfg['blocks']:
        for pair in order(block):
            path=ROOT/'cells'/f'{block:03}_{pair:02}.npz'
            if path.exists():continue
            while not stop(tag) and (pause.exists() or time.time()-hb.stat().st_mtime>80):
                if time.time()-hb.stat().st_mtime>140:return
                time.sleep(4)
            if stop(tag):return
            with path.with_suffix('.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if path.exists():continue
                t=time.time()
                x=play(pair,seed(block))
                with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as fp:
                    np.savez_compressed(fp,index=[block,pair],seat=SEATS,programs=[PROGRAMS[i] for i in PAIRS[pair]],
                        seed=seed(block),key=KEY,scores100=(x//100).astype(np.int16),start=t,end=time.time(),
                        cfg=tag,gid=gid,node=NODE,slot=slot,protocol=cfg['protocol'])
                os.replace(fp.name,path)
                print(int(time.time()),block,int(pair),round(time.time()-t,2),flush=True)
    print('worker finished',flush=True)
def run(tag,gid,workers,threads,blocks):
    assert gid in (0,1) and tag.isalnum() and len(set(blocks))==len(blocks) and min(blocks)>=0
    assert 1<=workers<=(3 if NODE==70 else 5) and 1<=threads<=4 and workers*threads<=(7 if NODE==70 else 12)
    (ROOT/'cells').mkdir(exist_ok=True,parents=True)
    lock=(ROOT/f'gpu{gid}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not stop(tag) and not (ROOT/(tag+'.json')).exists()
    u=status()[gid]
    assert u[0]<25 and u[1]<800 and u[2]<75,u
    assert shutil.disk_usage(HERE).free>9*1024**3
    hb=ROOT/(tag+'.heartbeat')
    hold=ROOT/(tag+'.hold')
    cfg=dict(tag=tag,gid=gid,workers=workers,threads=threads,blocks=blocks,node=NODE,
       protocol=sha(HERE/'axis_plan.md'),start=time.time(),until=CUTOFF,device=ids()[gid],
       sources={f:sha(HERE/f) for f in ['axis_engine.py','axis_layout.py','axis_run.py','settings8.py','validation_device.py']})
    (ROOT/(tag+'.json')).write_text(json.dumps(cfg,indent=1)+'\n')
    hb.touch()
    def start(i):
        with (ROOT/f'{tag}_{i}.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-Bu',str(HERE/'axis_run.py'),'worker',tag,str(i)],
                stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        print('started',round(time.time()),gid,i,p.pid,flush=True)
        return p
    retry=[0]*workers
    ps={i:start(i) for i in range(workers)}
    last=0.
    while ps:
        time.sleep(8)
        try:
            stats=status()
            u,v=stats[gid],stats[1-gid]
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                       '--format=csv,noheader,nounits'],text=True,timeout=12)
            other=0
            for row in apps.splitlines():
                a=row.split(', ')
                if len(a)==3 and a[0]==ids()[gid] and int(a[1]) not in [p.pid for p in ps.values()]:
                    other+=int(a[2]) if a[2].isdigit() else 1000
            if u[2]>=86 or v[2]>=87 or shutil.disk_usage(HERE).free<7*1024**3:
                (ROOT/(tag+'.stop')).touch()
            if u[2]>=(82 if NODE==70 else 81) or v[2]>=84 or other>500:
                hold.touch()
            elif u[2]<=75 and v[2]<=81 and hold.exists():hold.unlink()
            hb.touch()
            if time.time()-last>55:
                with (ROOT/(tag+'.monitor')).open('a') as f:
                    f.write(json.dumps([round(time.time()),u,v,other,hold.exists(),len(ps)])+'\n')
                last=time.time()
        except Exception as e:print('guard',repr(e),flush=True)
        for i,p in list(ps.items()):
            if p.poll() is None:continue
            del ps[i]
            print('exit',i,p.returncode,time.time(),flush=True)
            if p.returncode and not stop(tag) and retry[i]<1:
                retry[i]+=1
                ps[i]=start(i)
    print('finished',round(time.time()),flush=True)

def progress():
    import collections
    now=time.time()
    files=list((ROOT/'cells').glob('*.npz'))
    by=collections.Counter(int(f.name[:3]) for f in files)
    data=dict(complete_blocks=sum(v==36 for v in by.values()),matches=len(files)*112,
              active={k:v for k,v in by.items() if v!=36},gpu=status(),
              flags=[f.name for f in ROOT.glob('*') if f.suffix in ['.hold','.stop']],
              errors=[f.name for f in ROOT.glob('*.log') if 'Traceback' in f.read_text()])
    for cfg in ROOT.glob('*.json'):
        q=json.loads(cfg.read_text())
        times=[f.stat().st_mtime for f in files if int(f.name[:3]) in q['blocks']]
        data[q['tag']]=[len(times),36*len(q['blocks']),
            round(len(times)*112/max(1,now-q['start']),3),
            round(112*sum(t>now-1800 for t in times)/1800,3),
            int(now-max(times)) if times else None]
    print(json.dumps(data))
if __name__=='__main__':
    a=sys.argv
    if a[1]=='worker':worker(a[2],int(a[3]))
    elif a[1]=='status':progress()
    elif a[1]=='run':
        blocks=list(range(int(a[6]),int(a[7]))) if len(a)==8 else list(map(int,a[6].split(',')))
        run(a[2],int(a[3]),int(a[4]),int(a[5]),blocks)
    else:raise ValueError(a)
