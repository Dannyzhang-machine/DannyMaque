"""Confirm staging is active and compare the same H3a block across devices."""
import numpy as np
import hashlib,sys,time
from arena import engine,setup,play,SEED,Q,F,backend,H,HERE,libriichi,specs
def main():
    shared=setup(0,'fast')
    path=HERE/'h3a_reference.npz' if shared else H/'results/H3a_q_g1a/parts/q_g1a__Clone_Furo/0000.npz'
    with np.load(path) as z:
        old_s,old_r=z['scores'],z['ranks']
        assert np.all(z['seeds']==SEED+np.arange(25))
    for n in [Q,F,'pi0','S42']:
        e=engine(n)
        print(n,'gpu_sp',e.gpu_sp,'transfer',e.graphed.transfer_dtype,'action_mode',e.branch_actions_only)
        print(n,hashlib.sha256(open(specs[n].split(':',1)[1],'rb').read()).hexdigest())
    if '--compare' in sys.argv:
        sc,rk=play([Q,F,F,F],SEED,25,backend.KEY)
        print('cross-node scores',int((sc==old_s).all(-1).sum()),'ranks',int((rk==old_r).all(-1).sum()))
        h=hashlib.sha256(sc.tobytes()+rk.tobytes()).hexdigest()[:16]
        print('hash',h,'baseline reference on same device',('aae6ba9b5ba53bbe' if shared else '6710d73c4e6ace79'))
        assert h==('aae6ba9b5ba53bbe' if shared else '6710d73c4e6ace79')
if __name__=='__main__': main()
