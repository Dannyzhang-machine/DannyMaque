"""Atomic resumable GPU evaluation, no optimizer or training."""
import jobs
from arena import HERE,setup,play,QSHA,qfile,torch,specs,libriichi
from pathlib import Path
import numpy as np
import os, sys, time, json, hashlib, argparse, fcntl, socket, tempfile, traceback

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',type=int,required=True)
    ap.add_argument('--slot',type=int,required=True)
    ap.add_argument('--slots',type=int,required=True)
    ap.add_argument('--from-q',type=int,default=0)
    ap.add_argument('--to-q',type=int,default=0)
    ap.add_argument('--transfer',action='store_true')
    ap.add_argument('--group',required=True)
    ap.add_argument('--mode',choices=['base','fast'],default='fast')
    ap.add_argument('--max-blocks',type=int,default=0)
    a=ap.parse_args()
    assert 0<=a.from_q<=a.to_q<=32 and 0<=a.slot<a.slots
    shared=setup(a.gpu,a.mode)
    assert os.environ['MJ_GRAPH_FIXED_BATCH']=='32'
    assert hashlib.sha256(qfile.read_bytes()).hexdigest()==QSHA
    assert not (shared and a.transfer)
    rows=list(jobs.transfer()) if a.transfer else []
    rows.extend(jobs.target(a.from_q,a.to_q))
    first=rows[a.slot::a.slots]
    count=0
    start=time.time()
    for tag,names,seed,key in first+rows:
        if (HERE/'logs'/f'{a.group}.stop').exists(): break
        dest=HERE/'parts'/f'{tag}.npz'
        if dest.exists(): continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.with_suffix('.lock').open('a') as lock:
            try: fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: continue
            if dest.exists(): continue
            t=time.time()
            sc,rk=play(names,seed,25,key)
            with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as fp:
                np.savez(fp,scores=sc,ranks=rk,names=names,seeds=seed+np.arange(25),
                         key=np.uint64(key),wall_seconds=time.time()-t,host=socket.gethostname(),
                         device=torch.cuda.get_device_name(a.gpu),pid=os.getpid(),mode=a.mode,gpu=a.gpu,sp=os.environ.get('MJ_GPU_SP_LIBRARY','off'),
                         group=a.group,completed=time.time())
                fp.flush()
            os.replace(fp.name,dest)
            count+=1
            print(time.strftime('%FT%T'),tag,count,round(time.time()-t,3),round(time.time()-start,3),flush=True)
            if a.max_blocks and count>=a.max_blocks: break
    print('end',count,time.time()-start,flush=True)

if __name__=='__main__': run()
