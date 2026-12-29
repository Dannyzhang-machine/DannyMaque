"""Decode the two fresh validation archives. The original simulators are not needed."""
from common8 import REPORT,readjson,digest
from validation_layout import *

def archive(mode):
    path=REPORT/f'validation_{mode}.npz'
    meta=readjson(path.with_suffix('.json'))
    assert digest(path)==meta['sha256'] and meta['mode']==mode
    protocol=digest(REPORT/'validation_plan.md')
    nb,nc,start,key=STUDY[mode]
    assert meta['games']==nb*nc*100
    with np.load(path,allow_pickle=False) as z:
        assert str(z['protocol'])==meta['protocol']==protocol
        np.testing.assert_array_equal(z['rosters'],[rosters(mode,b) for b in range(nb)])
        assert z['labels'].tolist()==list(LABELS if mode=='obs' else NEW_POL)
        assert z['opponents'].tolist()==list(OPP if mode=='obs' else NEW_OPP)
        assert int(z['seed'])==start and int(z['key'])==key
        x=z['values']
    assert x.shape[:4]==(nb,nc,25,4) and list(x.shape)==meta['size']
    assert len(meta['blocks'])==nb*nc
    for k,(b,c,slot,left,right,tag) in enumerate(meta['blocks']):
        assert (b,c)==divmod(k,nc) and left<=right
        conf=meta['source'][tag]
        assert conf['started']<left+1 and conf['protocol']==protocol and conf['device']==meta['device']
    x=x.swapaxes(1,2).reshape(nb*25,nc,4,*x.shape[4:])
    if mode=='obs':
        assert x.shape==(1200,11,4,4,3,len(LABELS))
        assert (np.diff(x,axis=3)>=0).all() and np.all(x[...,0]>=1)
    else:
        assert x.shape==(3600,16,4,4) and (x.sum(axis=-1)==1000).all()
    return x
