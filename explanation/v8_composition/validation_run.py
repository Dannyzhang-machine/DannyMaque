"""Resumable experiment confined to GPU 0. The GPU 1 jobs are not modified."""
from validation_device import env,GPU,SIB,health,HERE,sha,time,sys,os,subprocess
from validation_layout import *
import fcntl,tempfile,shutil,datetime as dt
CAP=dt.datetime(2026,12,18,8,40,tzinfo=dt.timezone.utc).timestamp()

def observations(a,names,base,key,root):
    models=[a.engine(v) for v in dict.fromkeys(names)]
    unique=list(dict.fromkeys(names))
    layout=[unique.index(n) for n in names]
    seats=[layout[-r:]+layout[:-r] for r in range(4)]*25
    seeds=[(s,key) for s in range(base,base+25) for _ in range(4)]
    with tempfile.TemporaryDirectory(dir=root,prefix='active_') as tmp:
        table=a.libriichi.arena.Table(disable_progress_bar=True,log_dir=tmp)
        paths=[f'{j}.json.gz' for j in range(100)]
        res=table.play(models,seats,seeds,paths)
        assert len(res)==100
        sc=np.array([v[0] for v in res])
        # PyO3 can expose a Rust u8 array as a single bytes object.
        rk=np.array([list(v[1]) for v in res],dtype=np.int8)
        assert rk.shape==sc.shape==(100,4)
        assert np.all(sc.sum(1)==100000)
        assert np.array_equal(np.argsort(np.argsort(-sc,axis=-1,kind='stable'),axis=-1),rk)
        y=np.stack([summarize(Path(tmp)/path,j%4) for j,path in enumerate(paths)])
        assert y.shape==(100,len(TIME),3,len(LABELS))
        return y.reshape(25,4,len(TIME),3,len(LABELS))

def halted(path,tag):
    return (time.time()>=CAP or (path/'stop').exists() or (path/(tag+'.stop')).exists())

def work(mode,tag,threads,idx):
    root=HERE/'validation'/mode
    control=root/(tag+'.heartbeat')
    hold=root/(tag+'.hold')
    cfg=json.loads((root/(tag+'.json')).read_text())
    a=env(threads)
    blocks,cells,_,_=STUDY[mode]
    rng=np.random.default_rng(261223+blocks)
    for b in range(blocks):
        for cell in rng.permutation(cells):
            path=root/'parts'/f'{b:03}_{cell:02}.npz'
            if path.exists():continue
            while not halted(root,tag) and (hold.exists() or time.time()-control.stat().st_mtime>90):
                if time.time()-control.stat().st_mtime>150:return
                time.sleep(4)
            if halted(root,tag):return
            with path.with_suffix('.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if path.exists():continue
                t=time.time()
                names,seed,key=assignment(mode,b,cell)
                if mode=='obs':
                    data=observations(a,names,seed,key,root)
                else:
                    sc,rk=a.play(names,seed,25,key)
                    assert np.array_equal(np.argsort(np.argsort(-sc,axis=-1,kind='stable'),axis=-1),rk)
                    assert (sc%100==0).all() and (sc.sum(-1)==100000).all()
                    data=(sc//100).astype(np.int16)
                    assert np.array_equal(sc,data.astype(int)*100)
                with tempfile.NamedTemporaryFile(dir=root,delete=False) as fp:
                    np.savez_compressed(fp,values=data,seed=seed,key=key,index=[b,cell],names=names,
                         start=t,end=time.time(),tag=tag,protocol=cfg['protocol'],slot=idx)
                os.replace(fp.name,path)
                print(int(time.time()),b,int(cell),round(time.time()-t,3),flush=True)
    print('finished',idx,flush=True)

def run(mode,tag,workers,threads):
    assert mode in STUDY and tag.isalnum() and workers in (1,2,3) and 1<=threads<=4 and workers*threads<=7
    root=HERE/'validation'/mode
    (root/'parts').mkdir(exist_ok=True,parents=True)
    lock=(root.parent/'exclusive').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not halted(root,tag) and not (root/(tag+'.json')).exists()
    u,v=health()
    assert u[0]<20 and u[1]<600 and u[2]<75 and v[2]<85,(u,v)
    assert shutil.disk_usage(HERE).free>10*1024**3
    check=json.loads((HERE/'validation_pilot.json').read_text())
    assert check['trial']==check['repeated'] and check['gpu']==GPU
    hb=root/(tag+'.heartbeat')
    hold=root/(tag+'.hold')
    stop=root/(tag+'.stop')
    cfg=dict(tag=tag,mode=mode,started=time.time(),workers=workers,threads=threads,device=GPU,
        until=CAP,protocol=sha(HERE/'validation_plan.md'),pilot=sha(HERE/'validation_pilot.json'),
        shas={f.name:sha(f) for f in HERE.glob('validation_*.py')})
    (root/(tag+'.json')).write_text(json.dumps(cfg,indent=1)+'\n')
    hb.touch()
    def start(idx):
        argv=[sys.executable,'-Bu',str(HERE/'validation_run.py'),'worker',mode,tag,str(threads),str(idx)]
        with (root/f'{tag}_{idx}.log').open('a') as f:
            p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        print('started',time.time(),idx,p.pid,flush=True)
        return p
    retry=[0]*workers
    ps={i:start(i) for i in range(workers)}
    last=0
    while ps:
        time.sleep(8)
        try:
            u,v=health()
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                      '--format=csv,noheader,nounits'],text=True,timeout=10)
            other=0
            for line in apps.splitlines():
                parts=[p.strip() for p in line.split(',')]
                if len(parts)!=3 or parts[0]!=GPU:continue
                if int(parts[1]) not in [p.pid for p in ps.values()]:
                    other+=int(parts[2]) if parts[2].isdigit() else 1000
            if u[2]>=86 or v[2]>=86 or shutil.disk_usage(HERE).free<8*1024**3:stop.touch()
            if u[2]>=81 or v[2]>=83 or other>500:hold.touch()
            elif u[2]<=75 and v[2]<=80 and hold.exists():hold.unlink()
            hb.touch()
            if time.time()-last>=55:
                with (root/(tag+'.monitor')).open('a') as fp:
                    fp.write(json.dumps([round(time.time()),u,v,other,len(ps),hold.exists()])+'\n')
                last=time.time()
        except Exception as e:print('guard',repr(e),flush=True)
        for idx,p in list(ps.items()):
            if p.poll() is None:continue
            del ps[idx]
            print('exit',idx,p.returncode,time.time(),flush=True)
            if p.returncode and not halted(root,tag) and retry[idx]<1:
                retry[idx]+=1
                ps[idx]=start(idx)
    print('finished session',time.time(),flush=True)

def progress(mode):
    root=HERE/'validation'/mode
    paths=list((root/'parts').glob('*.npz'))
    t=time.time()
    times=sorted(p.stat().st_mtime for p in paths)
    first=min((json.loads(f.read_text())['started'] for f in root.glob('*.json')),default=t)
    stats=dict(mode=mode,games=100*len(paths),goal=100*STUDY[mode][0]*STUDY[mode][1],
           average=round(len(paths)*100/max(1,t-first),3),
           recent={s:round(100*sum(a>t-s for a in times)/s,2) for s in [300,1800,3600]},
           last_age=round(t-times[-1]) if times else None,
           flags=[f.name for f in root.glob('*') if f.suffix in ['.hold','.stop']],
           log_error=[f.name for f in root.glob('*.log') if 'Traceback' in f.read_text()])
    print(json.dumps(stats))
if __name__=='__main__':
    opt=sys.argv[1]
    if opt=='status':
        print('GPU0 and GPU1',health())
        for m in STUDY:progress(m)
    else:
        mode,tag,x,y=sys.argv[2:]
        if opt=='worker':work(mode,tag,int(x),int(y))
        elif opt=='run':run(mode,tag,int(x),int(y))
        else:raise ValueError(opt)
