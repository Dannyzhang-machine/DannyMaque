"""Hardware-local runner. Same two mixed-precision environments as the main panel."""
from settings8 import HERE,NODE,sha,setup,sys,os,json
from axis_layout import *
from pathlib import Path
from functools import lru_cache
import tempfile,hashlib,time
from validation_device import env,health
READER='22059fdbd5a813653362db7870cd1ad730948542f32da29b9f044dd3fd5d3768'
def engines(gid,threads):
    assert gid in (0,1)
    if NODE==70 and gid==0:
        a=env(threads)
    else:
        a=setup(threads,gid if NODE==25 else 0)
    pilot=json.loads((HERE/f'pilot{NODE}_{gid if NODE==25 else 0}.json').read_text())
    assert sha(a.libriichi.__file__)==pilot['simulator']
    for k in PROGRAMS[:7]:
        assert sha(a.specs[k].split(':',1)[1])==pilot['weights'][k]
    from reader import RiskAwareReader
    assert sha(HERE.parent/'reader.py')=='07c1bf212a6423cafbac0e240725966532d902b57bec8233dbed7fe94eb3a6a4'
    assert sha(HERE.parent/'predict.py')=='2c1172ca9749e7b2a1fde36f348636edff8a7cc90c19970a3826817c75a49dce'
    path=HERE/'L1_rules.pt' if NODE==70 else HERE.parent/'runs/fix_4080/ai_models/L1.pt'
    assert sha(path)==READER
    @lru_cache(maxsize=9)
    def make(k):
        if k in PROGRAMS[:7]:return a.engine(k)
        assert k in PROGRAMS[7:]
        cfg=dict(model=str(path) if k=='L1' else 'none',call_policy=a.specs['pi0'],
                  risk_scale=1.3 if k=='L1' else 0.,base_loss=5200.,
                  rank_multipliers=[1.,1.,1.,1.],rule='rank')
        if NODE==25:
            stored=HERE.parent/'runs/fix_4080/calib'/('reader_rank.json' if k=='L1' else 'reader_sp_open.json')
            assert json.loads(stored.read_text())==cfg
        with tempfile.TemporaryDirectory(dir=HERE,prefix='axis_reader_') as d:
            c=Path(d)/'reader.json';c.write_text(json.dumps(cfg))
            return RiskAwareReader(c,a.device,k)
    def play(pair,base,key=KEY):
        models=[make(PROGRAMS[j]) for j in PAIRS[pair]]
        seats=[list(q) for q in SEATS]*WIDTH
        seeds=[(s,key) for s in range(base,base+WIDTH) for _ in SEATS]
        result=a.libriichi.arena.Table(disable_progress_bar=True).play(models,seats,seeds)
        x=np.asarray([v[0] for v in result],dtype='i4').reshape(WIDTH,14,4)
        rk=np.asarray([list(v[1]) for v in result],dtype='i1').reshape(WIDTH,14,4)
        check(x)
        np.testing.assert_array_equal(rk,np.argsort(np.argsort(-x,kind='stable',axis=-1),axis=-1))
        return x
    return play
def pilot(gid):
    if NODE==70:
        u,v=health()
        g=[u,v][gid]
        assert g[1]<500 and g[2]<75
    play=engines(gid,3 if NODE==70 else 2)
    rows=[]
    for pair in [(0,7),(0,8),(0,1),(7,8),(0,7)]:
        if NODE==70:
            u,v=health()
            if max(u[2],v[2])>=85:raise RuntimeError('temperature limits')
        t=time.time()
        x=play(PAIRS.index(pair),2612159900,0x56385058)
        h=hashlib.sha256(x.tobytes()).hexdigest()[:16]
        rec=[pair,h,round(time.time()-t,3)]
        print('sample',rec,flush=True)
        rows.append(rec)
    assert rows[0][1]==rows[-1][1]
    (HERE/f'axis_pilot{NODE}_{gid}.json').write_text(json.dumps(dict(when=time.time(),rows=rows))+'\n')
if __name__=='__main__':pilot(int(sys.argv[1]))
