"""Check every assigned seed, placement, lineup, public counter and job hash.
No labels are inferred or results analyzed before the full stage is present.
"""
from validation_layout import *
from validation_device import HERE,GPU,sha,sys
def public_check(y):
    assert y.dtype==np.int16 and y.shape==(25,4,4,3,len(LABELS))
    a=y.reshape(-1,4,3,len(LABELS))
    assert np.all(a>=0)
    assert np.all(np.diff(a,axis=1)>=0)
    assert np.all(a[:,:,:,0]==a[:,:,0:1,0])
    n=a[:,-1,0,0]
    assert np.all(a[:,0,:,0]==1) and np.all(n>0)
    for k in (1,2):
        assert np.array_equal(a[:,k,0,0],np.minimum(n,TIME[k]))
    for i,j in [(2,1),(3,1),(4,3),(5,3),(6,3),(10,0),(11,0),(12,11),(14,10),(15,1)]:
        assert np.all(a[...,i]<=a[...,j])
    assert np.all(a[...,10]<=a[...,7:10].sum(-1))
    assert np.all(a[...,5]+a[...,6]<=a[...,3])
def pack(mode):
    nb,nc,start,key=STUDY[mode]
    root=HERE/'validation'/mode
    input_files=sorted((root/'parts').glob('*.npz'))
    assert len(input_files)==nb*nc
    cfg={f.stem:json.loads(f.read_text()) for f in root.glob('*.json')}
    protocol=sha(HERE/'validation_plan.md')
    for c in cfg.values():
        assert c['device']==GPU and c['protocol']==protocol and c['pilot']==sha(HERE/'validation_pilot.json')
    data=[]
    logs=[]
    for k,p in enumerate(input_files):
        b,c=divmod(k,nc)
        assert p.stem==f'{b:03}_{c:02}'
        players,base,rule=assignment(mode,b,c)
        with np.load(p,allow_pickle=False) as z:
            assert z['index'].tolist()==[b,c]
            assert int(z['seed'])==base and int(z['key'])==rule
            assert z['names'].tolist()==players and str(z['protocol'])==protocol
            tag=str(z['tag'])
            for f in ['validation_layout.py','validation_device.py','validation_run.py']:
                assert cfg[tag]['shas'][f]==sha(HERE/f)
            assert cfg[tag]['started']<=float(z['start'])<=float(z['end'])
            assert 0<=int(z['slot'])<cfg[tag]['workers']
            y=z['values']
            if mode=='obs':
                public_check(y)
            else:
                assert y.dtype==np.int16 and y.shape==(25,4,4)
                assert (y.sum(-1)==1000).all()
            data.append(y)
            logs.append([b,c,int(z['slot']),int(z['start']),int(z['end']),tag])
    x=np.stack(data).reshape(nb,nc,*y.shape)
    players=OPP if mode=='obs' else NEW_OPP
    path=HERE/f'validation_{mode}.npz'
    np.savez_compressed(path,values=x,labels=LABELS if mode=='obs' else NEW_POL,opponents=players,
                        seed=start,key=key,protocol=protocol,rosters=[rosters(mode,b) for b in range(nb)])
    meta=dict(protocol=protocol,sha256=sha(path),size=x.shape,mode=mode,device=GPU,source=cfg,
              blocks=logs,games=nb*nc*100,pilot=json.loads((HERE/'validation_pilot.json').read_text()))
    path.with_suffix('.json').write_text(json.dumps(meta)+'\n')
    print('Complete',path.name,x.shape,meta['games'],meta['sha256'])
if __name__=='__main__':pack(sys.argv[1])
