"""Change only the number of processes or future groups, after completing active blocks."""
import sys,os,time,json,fcntl
from settings8 import HERE,device_stats
old,new=sys.argv[1:3]
logs=HERE/'logs'
assert (logs/(old+'.json')).is_file() and not (logs/(new+'.json')).exists()
assert not (logs/'stop').exists()
(logs/(old+'.stop')).touch()
with (logs/'core.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
for _ in range(80):
    stats=device_stats()
    if all(used<1000 and util<20 and temp<70 for util,used,temp,power in stats):break
    time.sleep(4)
else: raise RuntimeError('device busy, check before restarting')
print('handoff',old,new,stats,flush=True)
os.execv(sys.executable,[sys.executable,'-Bu',str(HERE/'start8.py'),*sys.argv[2:]])
