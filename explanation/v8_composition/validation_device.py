"""Isolated validation on the previously unoccupied physical device.
User authorized both 3090 Ti devices on Dec 17. The primary worker is unchanged.
"""
from settings8 import HERE,PRE,NODE,os,sys,sha,conf,json,subprocess
import time, numpy as np
GPU='GPU-1d11d18b-4642-144b-18b7-62516c00b2a5'
SIB='GPU-36e24ff0-3dd7-6d28-84cf-d69281d96e68'
QHASH='c005e094820e1dabb1309f05a675ca37458c6f8357d057bb91bfc6749909e6a4'
NEW_POL=('pi0','rl_v1','it240','q_g1a')
NEW_OPP=('saint3','S42','MortalC','q_g1b')
def env(threads=3):
    assert NODE==70
    conf(threads)
    os.environ['CUDA_VISIBLE_DEVICES']=GPU
    os.sched_setaffinity(0,set(range(7)))
    os.nice(9)
    import arena as a
    a.torch.set_num_threads(1)
    assert a.torch.cuda.device_count()==1
    a.device=a.torch.device('cuda',0)
    a.torch.cuda.set_device(a.device)
    a.fast=True
    h=HERE.parent/'v3_rules/results/G1b/attack_it240_from_it240/training/snapshots/it00150.pt'
    assert sha(h)==QHASH
    a.specs['q_g1b']='policy:'+str(h)
    pilot=json.loads((HERE/'pilot70_0.json').read_text())
    assert sha(a.libriichi.__file__)==pilot['simulator']
    assert sha(sys.modules['mjselfplay.evaluate'].__file__)==pilot['engine']
    for name,key in pilot['weights'].items():assert sha(a.specs[name].split(':',1)[1])==key
    return a

def health():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.used,temperature.gpu,power.draw',
        '--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()
    rows={a[0]:list(map(float,a[1:])) for a in [line.split(', ') for line in lines]}
    return rows[GPU],rows[SIB]

def pilot():
    u,v=health()
    assert u[0]<15 and u[1]<500 and u[2]<73 and v[2]<84,(u,v)
    a=env()
    for k in (*NEW_POL,*NEW_OPP):a.engine(k)
    def test(names,seed):
        start=time.time()
        x,y=a.play(names,seed,25,a.backend.KEY)
        r=np.argsort(np.argsort(-x,axis=-1,kind='stable'),axis=-1)
        assert np.array_equal(y,r)
        import hashlib
        h=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()[:16]
        print(h,round(time.time()-start,2),health(),flush=True)
        return h
    z=test([a.Q,a.F,a.F,a.F],a.SEED)
    assert z=='aae6ba9b5ba53bbe'
    trial=['it240',*NEW_OPP[1:]]
    v0=test(trial,a.SEED+1225)
    v1=test(trial,a.SEED+1225)
    assert v0==v1
    info=dict(device=a.torch.cuda.get_device_name(0),original=z,trial=v0,repeated=v1,
            weights={k:sha(a.specs[k].split(':',1)[1]) for k in (*NEW_POL,*NEW_OPP)},
            simulator=sha(a.libriichi.__file__),gpu=GPU,when=time.time(),torch=str(a.torch.__version__))
    (HERE/'validation_pilot.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':pilot()
