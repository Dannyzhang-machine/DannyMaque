"""Unit and integration tests on synthetic arrays. Does not read study outcomes."""
from common8 import *
from diagnostics8 import *
from oracle8 import *
import analyze_main as main
import time

def trials():
    from ordering8 import common_scale,all_menus
    rng=np.random.default_rng(261217)
    s=rng.uniform(-1,1,size=(270,4,3))
    st=np.arange(len(s))//45
    t=oracle(s,st=st,finite=True)
    vals=[]
    for sel in it.product(range(4),repeat=3):
        b=[]
        for x in range(4):
            v=np.mean([s[:,p,j]-s[:,x,j] for j,p in enumerate(sel)],axis=0)
            b.append(stats(v,st,alpha=.10/4)['hi'])
        vals.append(min(b))
    np.testing.assert_allclose(t['upper_t'],max(vals),atol=1e-12)
    conflict=np.tile(np.array([[.5,-.5],[-.5,.5]]),(60,1,1))
    one=oracle(conflict,st[:60])
    np.testing.assert_allclose(one['upper_t'],.5)
    np.testing.assert_allclose(one['plugin'],.5)
    # The quarter constant is sharp.
    np.testing.assert_allclose(np.ptp(conflict[0,:,0]-conflict[0,:,1]),4*one['plugin'])
    zero=np.zeros_like(conflict)
    assert oracle(zero,st[:60])['upper_t']==0
    assert qstat(s,st)['raw_rms']>0
    # Enumerated extremal support against the independent LP.
    h=rng.standard_normal((6,4))
    d=Hproj(h)
    combined=np.concatenate([h,d],axis=1)
    grid=np.vstack([np.eye(4),np.eye(4)[np.array(TH)].mean(1)])
    c=circuits(grid)
    np.testing.assert_allclose(c@combined.T,0,atol=1e-12)
    trial=rng.standard_normal((10,len(grid)))
    for x in trial:np.testing.assert_allclose(np.max(np.abs(c@x)),2*best_defect(x,grid),atol=1e-10)
    # Check predicted sign and 1/3 shrinkage when indexed by excluded rival.
    np.testing.assert_allclose(d[:,::-1]-d.mean(1,keepdims=True),-(h-h.mean(1,keepdims=True))/3,atol=1e-12)
    assert np.allclose(combined.mean(1),h.mean(1))
    # The best program is invariably the same. Two inferior programs swap.
    u=np.array([[1,1],[.5,-.5],[-.5,.5],[0,0],[.25,.25],[-1,-1]])
    multi=np.repeat(u[None],100,axis=0)
    strata=np.arange(100)//20
    v=all_menus(multi,strata)
    np.testing.assert_allclose(v['upper_max'],.5,atol=1e-10)
    np.testing.assert_allclose(v['per_size']['6']['upper_for_worst'],0,atol=1e-10)
    q=common_scale(multi,strata)
    np.testing.assert_allclose([q[k] for k in ['plugin','upper','lower']],[1,1,1],atol=1e-10)
    # Three distinct tables force a cycle of length three at margin 2,
    # although no two-table reversal is greater than 1 in both directions.
    m=np.array([[1,-1,0],[0,1,-1],[-1,0,1]]).T
    cycle=common_scale(np.repeat(m[None],100,axis=0),strata)
    np.testing.assert_allclose(cycle['plugin'],2)
    print('basic, oracle and LP tests passed')
def panel(mode='main'):
    rng=np.random.default_rng(191217+(mode!='main'))
    nt=8 if mode=='main' else 3
    x=rng.normal(0.,1.,size=(N,6,nt,4,4))
    z=np.round((x-x.mean(-1,keepdims=True))*100).astype('i4')*100
    z[...,3]=-z[...,:3].sum(-1)
    sc=z+25000
    r=ranks(sc)
    return sc,r
def integration():
    sc,r=panel()
    M=measures(sc,r)
    x=M['rank']
    for fn,val in [(main.sampling,x),(pairs_and_design,x),(main.breakdown,r),(composition_safety,x),
        (marginal_law_sensitivity,x),(compare_models,x),(main.stability,x),(main.scoring,M),
        (lambda v:resample_check(v,B=400),x)]:
        t=time.time()
        out=fn(val)
        print(fn.__name__,round(time.time()-t,3),flush=True)
        assert out
if __name__=='__main__':
    trials()
    integration()
