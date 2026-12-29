"""Run in a dedicated session with a heartbeat and temperature/occupancy guards.
Limits are local to this runner, do not change node or card settings.
Usage: python -Bu start8.py TAG SLOTS_PER_GPU THREADS [groups for gpu0] [groups for gpu1].
"""
from settings8 import *
from layout8 import NG,device
import re,time,fcntl,datetime as dt,shutil

def main():
    tag=sys.argv[1]
    assert re.fullmatch('[a-z0-9_]+',tag)
    per_gpu=int(sys.argv[2]); threads=int(sys.argv[3])
    assert 1<=per_gpu<=(5 if SHARED else 6) and 1<=threads<=5
    assert per_gpu*threads<=(12 if SHARED else 15)
    logs=HERE/'logs'
    logs.mkdir(exist_ok=True)
    os.chdir(HERE)
    lock=(logs/'core.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (logs/'stop').exists() and not (logs/(tag+'.stop')).exists()
    assert not (logs/(tag+'.json')).exists()
    until=dt.datetime(2026,12,18,2,35,tzinfo=dt.timezone.utc).timestamp()
    assert time.time()<until
    gpuids=range(len(GPUS[NODE]))
    groups={str(j):[g for g in range(NG) if device(g)==(NODE,j)] for j in gpuids}
    if sys.argv[4:]:
        assert len(sys.argv[4:])==len(gpuids)
        groups={str(j):[int(k) for k in sys.argv[4+j].split(',') if k] for j in gpuids}
    allgroups=sum(groups.values(),[])
    assert len(set(allgroups))==len(allgroups) and all(0<=n<NG for n in allgroups)
    pilots=[json.loads((HERE/f'pilot{NODE}_{j}.json').read_text()) for j in gpuids]
    assert all(x['repeat']==x['mixed'] for x in pilots)
    if SHARED: os.sched_setaffinity(0,set(range(3,14)))
    stats=device_stats()
    assert all(x[1]<1100 and x[0]<20 and x[2]<74 for x in stats),stats
    assert shutil.disk_usage(HERE).free>8*1024**3
    config=dict(shas={f.name:sha(f) for f in HERE.glob('*.py')},protocol=sha(HERE/'protocol.md'),tag=tag,groups=groups,
        hostname=HOST,started=time.time(),gpu=GPUS[NODE],until=until,per_gpu=per_gpu,threads=threads,python=sys.executable)
    (logs/(tag+'.json')).write_text(json.dumps(config,indent=2)+'\n')
    hb=logs/(tag+'.heartbeat')
    hb.touch()
    def spawn(g,j):
        f=logs/f'{tag}_{g}_{j}.log'
        args=[sys.executable,'-Bu',str(HERE/'worker8.py'),tag,str(threads),str(g),str(j),str(until)]
        with f.open('a') as fp:
            p=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=fp,stderr=subprocess.STDOUT)
        print('start',round(time.time()),g,j,p.pid,flush=True)
        return p
    procs={(g,j):spawn(g,j) for j in range(per_gpu) for g in gpuids if groups[str(g)]}
    retries={k:0 for k in procs}
    pidfile=logs/f'{tag}.pid'
    pidfile.write_text(str(os.getpid())+'\n')
    last_log=0
    stop=logs/(tag+'.stop')
    while procs:
        time.sleep(8)
        try:
            stats=device_stats()
            du=shutil.disk_usage(HERE).free//2**20
            if du<7000: stop.touch()
            outside=[[] for _ in gpuids]
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=12)
            for line in apps.splitlines():
                parts=[k.strip() for k in line.split(',')]
                if len(parts)!=3 or parts[0] not in GPUS[NODE]: continue
                if int(parts[1]) not in [p.pid for p in procs.values()]:
                    outside[GPUS[NODE].index(parts[0])].append(int(parts[2]) if parts[2].isdigit() else 1000)
            for g,(util,used,temp,power) in enumerate(stats):
                hold=logs/f'{tag}.{g}.hold'
                if temp>=87 or used>21500 and SHARED:stop.touch()
                if temp>=(82 if SHARED else 81) or sum(outside[g])>500:
                    hold.touch()
                elif temp<=75 and hold.exists():hold.unlink()
            hb.touch()
            if time.time()-last_log>55:
                with (logs/f'{tag}.monitor').open('a') as f:
                    f.write(json.dumps([int(time.time()),stats,[sum(v) for v in outside],os.getloadavg()[0],du,len(procs)])+'\n')
                last_log=time.time()
        except Exception as e:
            print('guard',repr(e),flush=True)
        for key,p in list(procs.items()):
            if p.poll() is None:continue
            del procs[key]
            print('exit',int(time.time()),key,p.returncode,flush=True)
            if p.returncode and retries[key]<1 and time.time()<until and not stop.exists() and not (logs/'stop').exists():
                procs[key]=spawn(*key)
                retries[key]+=1
    print('session finished',round(time.time()),flush=True)
if __name__=='__main__':main()
