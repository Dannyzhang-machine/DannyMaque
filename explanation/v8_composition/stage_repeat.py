"""Prepare the two-plus-one extension without touching a running primary queue.
Copy the same guarded runner into its own exclusive output tree beside v8_composition.
Creates no scheduled jobs and plays no games.
"""
from settings8 import HERE,NODE,sha
import json, subprocess,sys
from layout_repeat import pairs,GRID,device,NG
def stage():
    sub=HERE.parent/'v8_partitions'
    sub.mkdir(exist_ok=True)
    files=[('third_order_plan.md','protocol.md'), ('layout_repeat.py','layout8.py')]
    files.extend((s,s) for s in ['settings8.py','worker8.py','start8.py','handoff.py','progress.py'])
    files.extend((p.name,p.name) for p in sorted(HERE.glob(f'pilot{NODE}_?.json')))
    for src,dst in files:
        target=sub/dst
        data=(HERE/src).read_bytes()
        if target.exists() and target.stat().st_size>0:
            assert sha(HERE/src)==sha(target),str(target)
        else:
            with target.open('wb') as f:f.write(data)
    check=subprocess.run([sys.executable,'-B','-c','from layout8 import *;print(len(GRID),len(T),pairs())'],
        cwd=sub,check=True)
    print('assigned',NODE,[g for g in range(NG) if device(g)[0]==NODE],flush=True)
    print('runner',sha(sub/'start8.py'),'schedule',sha(sub/'layout8.py'),'protocol',sha(sub/'protocol.md'))
if __name__=='__main__':stage()
