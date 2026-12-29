"""Change a running group's parameters without interrupting any wall/seat block."""
import os, sys, json, time, fcntl, socket
from pathlib import Path
here=Path(__file__).resolve().parent
os.chdir(here)
old,new=sys.argv[1:3]
logs=here/'logs'
assert (logs/f'{old}.json').exists() and not (logs/f'{new}.json').exists()
if os.environ.get('MJ_GPU_SP_LIBRARY','')=='auto':
    expected=1 if socket.gethostname()=='alen-computer-2nd' else 2
    assert (logs/'spcheck.log').read_text().count('matched 100 of 100')==expected
print('Handoff requested',old,new,time.time(),flush=True)
(logs/f'{old}.stop').touch()
with (logs/f'{old}.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
print('Handoff ready',time.time(),flush=True)
os.execv(sys.executable,[sys.executable,'-Bu','launch.py',*sys.argv[2:]])
