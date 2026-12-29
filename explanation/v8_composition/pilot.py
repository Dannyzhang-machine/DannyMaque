"""Replay old walls, verify backend and checkpoint identities on both nodes."""
from settings8 import *
import time
a=setup(2,int(sys.argv[1]))
import numpy as np
data=dict(weights={k:sha(v.split(':',1)[1]) for k,v in a.specs.items()},torch=a.torch.__version__,
          simulator=sha(a.libriichi.__file__),engine=sha(sys.modules['mjselfplay.evaluate'].__file__),
          python=sys.version.split()[0],gpu=a.torch.cuda.get_device_name(int(sys.argv[1])))
print(json.dumps(data),flush=True)
def trial(names,seed):
    t=time.monotonic()
    sc,rk=a.play(names,seed,25,a.backend.KEY)
    np.testing.assert_array_equal(rk,np.argsort(np.argsort(-sc,axis=-1,kind='stable'),axis=-1))
    h=hashlib.sha256(sc.tobytes()+rk.tobytes()).hexdigest()[:16]
    print('wall',seed,names,h,round(time.monotonic()-t,2),flush=True)
    return h
data['replay']=trial([a.Q,a.F,a.F,a.F],a.SEED)
assert data['replay']==('aae6ba9b5ba53bbe' if SHARED else '6710d73c4e6ace79')
data['mixed']=trial(['it240','Clone_Menzen','m582500','m298k'],a.SEED+775)
data['repeat']=trial(['it240','Clone_Menzen','m582500','m298k'],a.SEED+775)
assert data['mixed']==data['repeat']
for n in ['rl_v1','pi0','saint3','S42']: a.engine(n)
data['memory_mib']=a.torch.cuda.max_memory_reserved()//2**20
(HERE/f'pilot{NODE}_{sys.argv[1]}.json').write_text(json.dumps(data,indent=2)+'\n')
print('ok',data['memory_mib'],flush=True)
