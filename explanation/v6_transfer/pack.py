"""Sanity-check atomic simulation results before exporting the compressed outcomes."""
from pathlib import Path
from collections import Counter
import hashlib, os, json, sys
from jobs import HERE, plan
import numpy as np

def read(part,tag,names,seed,key):
    f=part/f'{tag}.npz'
    with np.load(f,allow_pickle=False) as z:
        assert list(z['names'])==names and int(z['key'].item())==key,tag
        np.testing.assert_array_equal(z['seeds'],seed+np.arange(25))
        sc=z['scores']
        rk=z['ranks']
        assert sc.shape==rk.shape==(25,4,4)
        assert (np.sort(rk,axis=2)==np.arange(4)).all() and (sc.sum(2)==100000).all()
        assert (np.diff(np.take_along_axis(sc,rk.argsort(axis=2),axis=2),axis=2)<=0).all()
        return (tag,rk,sc,z['group'].item(),z['device'].item(),
                float(z['wall_seconds']),float(z['completed']),z['mode'].item())

def main(label):
    root=HERE/'parts'
    rows=plan()
    paths={p.relative_to(root).with_suffix('').as_posix() for p in root.glob('*/*/*.npz')}
    assert paths<={r[0] for r in rows}
    vals=[read(root,*row) for row in rows if row[0] in paths]
    assert len(vals)==len(paths) and len(vals)>0
    descriptions=['tags','ranks','scores','groups','devices','elapsed','ends','inference']
    packed=dict(zip(descriptions,map(np.array,zip(*vals))))
    out=HERE/(label+'.npz')
    tmp=out.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**packed)
    os.replace(tmp,out)
    print('Total',len(vals)*100,dict(Counter(p.split('/')[0] for p in paths)),out.name)
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest())
    for name in np.unique(packed['groups']):
        take=packed['groups']==name
        stamps=packed['ends'][take]
        secs=packed['elapsed'][take]
        print(str(name),len(secs),'blocks',round(len(secs)*100/(stamps.max()-(stamps-secs).min()),2),'games/s')
if __name__=='__main__':main(sys.argv[1])
