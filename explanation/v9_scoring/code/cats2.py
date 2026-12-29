import re, sys
from collections import Counter
IDLE = ("futex","pthread_cond","__GI___poll","epoll_wait","nanosleep","sem_wait","__lll_lock_wait","clock_nanosleep","do_futex_wait","sched_yield","std::thread::park","WaitGroup::wait")
text=open(sys.argv[1],errors="replace").read()
c=Counter(); total=busy=0
for th in re.split(r"\nThread \d+ ", text)[1:]:
    frames=re.findall(r"^#\d+\s+(?:0x[0-9a-f]+ in )?(.+?)(?: \(|$)", th, re.M)
    if not frames: continue
    total+=1
    if any(k in " ".join(frames[:3]) for k in IDLE): continue
    busy+=1
    s=" | ".join(frames)
    sp = any(x in s for x in ("algo::sp::","SPCalculator","neighbor_shanten"))
    if "encode_sp_staging" in s: k="encode_sp_staging"+(" [SP calc]" if sp else "")
    elif "encode_obs" in s: k="encode_obs"+(" [SP calc]" if sp else " [other]")
    elif "set_scene" in s: k="set_scene other"
    elif "Job::poll" in s or "::poll" in s: k="sim poll"+(" [SP calc]" if sp else "")
    elif "commit" in s or "get_reaction" in s or "evaluate" in s: k="commit/evaluate"
    elif "build_job" in s: k="build_job"
    elif "rayon" in s: k="rayon other: "+frames[0][:50]
    elif any(x in s for x in ("torch","at::","c10::","cuda")): k="torch/cuda"
    elif "Py" in s: k="python"
    else: k="other: "+frames[0][:60]
    c[k]+=1
print("busy",busy,"of",total)
for k,v in c.most_common(25): print(f"{v:5d} {100*v/busy:5.1f}%  {k}")
