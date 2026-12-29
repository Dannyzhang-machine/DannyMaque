"""End-to-end test: create mock score archives in an isolated temp folder.
Use synthetic games with controlled policies and known marginal effects.
Does not access any study archive or outcome and deletes only its own temporary files.
"""
import os, tempfile,contextlib,io
import common8 as C
import analyze_main, analyze_repeat, verify8, horizons, ordering8, batch_stability
from common8 import *

def simulate(folder,mode,seed):
    rng=np.random.default_rng(seed)
    pilot_group={}
    for node in (25,70):
        groups=[k for k in range(32) if more.device(k)[0]==node]
        grid=first if mode=='main' else more
        law='protocol.md' if mode=='main' else 'third_order_plan.md'
        if not (folder/law).exists():(folder/law).write_text('MOCK\n')
        protocol=digest(folder/law)
        count=len(grid.T)
        scores=rng.integers(-120,121,size=(len(groups),6,6,count,25,4,4),dtype=np.int16)
        # Force a common top candidate plus two special responders.
        for rot in range(4):
            scores[:,:,2,:,:,rot,rot]+=13
            scores[:,:,0,0,:,rot,rot]+=18
            scores[:,:,3,1,:,rot,rot]+=9
        scores-=np.round(scores.sum(-1,keepdims=True)/4.).astype('i2')
        scores[...,3]-=scores.sum(-1).astype('i2')
        scores+=250
        assert np.all(scores.sum(-1)==1000)
        tag=f'{mode}{node}'
        p=folder/(tag+'.npz')
        np.savez_compressed(p,scores100=scores,mode=mode,node=node,seed=grid.BASE,key=grid.KEY,
                           groups=groups,protocol=protocol,weight_hashes=['mock'])
        conf=dict(groups={str(s):[k for k in groups if more.device(k)[1]==s] for s in (0,1)},started=100)
        anchors=[(6*k+j,c,101,102,0,tag) for k in groups for j in range(6) for c in range(6*count)]
        (folder/(tag+'.json')).write_text(json.dumps(dict(sha256=digest(p),groups=groups,
                                  protocol=protocol,configs={tag:conf},anchors=anchors)))
def smoke():
    import time
    start=time.time()
    with tempfile.TemporaryDirectory(prefix='qa_',dir=HERE) as tmp:
        root=Path(tmp)
        (root/'old_ratings.json').write_text(json.dumps(dict(values={k:i/20 for i,k in enumerate(POL) if i!=3})))
        for x in [C,analyze_main,analyze_repeat,verify8,horizons,ordering8,batch_stability]: x.REPORT=root
        simulate(root,'main',19)
        simulate(root,'repeat',20)
        for func in (analyze_main.main,analyze_repeat.run,horizons.run,ordering8.run,
                     lambda:ordering8.run(True),lambda:batch_stability.run(True),lambda:verify8.main(True)):
            capture=io.StringIO()
            with contextlib.redirect_stdout(capture):func()
            print('synthetic',func.__module__,int(time.time()-start),'s OK',flush=True)
        for f in root.glob('*.json'):
            assert not any(w in f.read_text() for w in ['NaN','Infinity'])
        print('only mock archives used, test complete',flush=True)
if __name__=='__main__':smoke()
