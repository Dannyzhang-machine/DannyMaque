"""Independent, resumable tournament workers: each round covers 15 combinations x four rotations."""
import json,os,sys,time,collections
from pathlib import Path
from sixway import NAMES,MODELS,GROUPS,KEY,OUT,W,boot,digest,save,load_libriichi,players,play,schedule
from itertools import permutations
def run():
    name,job_id,start,step,count,stop=sys.argv[1:]
    start,step,count,stop=map(int,(start,step,count,stop))
    assert step>=count>0 and start>=0
    root=W/name
    folder=root/'raw'
    folder.mkdir(parents=True,exist_ok=True)
    wall_origin={'timing':628000000,'main':629000000}[name]
    rows,_=schedule(0,6,wall_origin)
    assert len(rows)==len(set(map(tuple,rows)))==360
    period=time.monotonic()
    boot()
    bots=players('pool')
    native=load_libriichi()
    assert Path(native.__file__).resolve()==(W/'native/libriichi.so').resolve()
    assert all(b.branch_actions_only for b in bots)
    assert all(b.graphed.buckets==(64,) for b in bots[2:])
    assert all(not b.gpu_sp for b in bots)
    table=native.arena.Table()
    sha={n:digest(MODELS[n].split(':',1)[1]) for n in NAMES[2:]}
    for branch in ['human_weights','human_pay']:
        sha[branch]=digest(OUT/branch/'L1.pt')
    version={x:digest(Path(__file__).parent/x) for x in ['sixway.py','sixway_fast.py','sixway_group.py','sixway_run.py','sixway_native.py','pay.py']}
    common=dict(names=NAMES,origin=wall_origin,key=KEY,weights=sha,native=digest(native.__file__),scripts=version,
        rule='Full Tenhou hanchan. L1 frozen human probability x conditional payment, gamma=1. SP-Open no risk. Both use pi0 calls and quads, declare if minimum predicted risk <=0.20 (zero for SP). Own win always taken. Use 40x outs on fallback.',
        seats='15 combinations per round, one independent seed per combination. Four rotations each. Six rounds cover all 24 relative/absolute permutations.',
        results='[scores,zero-based ranks,hands,draws,per-seat stats]',stats=['wins','tsumos','rons','win_points','dealins','dealin_points','riichi','riichi_wins','riichi_dealins','calls','call_wins','call_dealins','dama_wins','positive_draws'])
    job=dict(config=common,start=start,step=step,count=count,stop=stop,job=job_id,
        cpu=sorted(os.sched_getaffinity(0)),env={k:v for k,v in os.environ.items() if k.startswith(('MJ_','RAYON_','CUDA_VISIBLE','CUDA_DEVICE_ORDER','OMP_NUM_'))})
    save(root/('worker-'+job_id+'.json'),job)
    config_sha=__import__('hashlib').sha256(json.dumps(common,sort_keys=True).encode()).hexdigest()
    print(time.ctime(),'ready',job_id,config_sha,flush=True)
    n=0
    for r in range(start,stop,step):
        length=min(count,stop-r)
        path=folder/f'{r:05d}.json'
        if path.exists():
            prev=json.loads(path.read_bytes())
            assert prev['fingerprint']==config_sha and prev['rounds']==length
            continue
        capture=play(table,bots,r,length,wall_origin)
        lineups,keys=schedule(r,length,wall_origin)
        capture.update(job=job_id,seats=lineups,wall=[s[0] for s in keys],fingerprint=config_sha)
        save(path,capture)
        n+=len(lineups)
        print(time.ctime(),'rounds',r,r+length,'matches',len(lineups),'seconds',round(capture['seconds'],2),
              'rate',round(len(lineups)/capture['seconds'],3),'elapsed',round(time.monotonic()-period,2),flush=True)
    print(time.ctime(),'complete',n,flush=True)
if __name__=='__main__':
    run()
