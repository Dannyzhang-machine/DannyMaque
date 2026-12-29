"""On the node: independent validation and lossless score compression.
No outcomes are printed. A pack is released only after the requested local
design is complete. For checks on the two nodes collected locally, see verify8.
"""
import argparse
import numpy as np
from pathlib import Path
import time,json,hashlib
import layout8 as primary
import layout_repeat as extra
from settings8 import HERE,NODE,sha

def rebuild(scores):
    return np.argsort(np.argsort(-scores,axis=-1,kind='stable'),axis=-1)

def pack(mode):
    grid=primary if mode=='main' else extra
    base=HERE if mode=='main' else HERE.parent/'v8_partitions'
    rows=[g for g in range(extra.NG) if extra.device(g)[0]==NODE]
    jobs=sorted((i,j) for g in rows for i in range(g*6,g*6+6) for j in range(len(grid.T)*len(grid.POL)))
    done=sorted((int(p.parent.name),int(p.stem)) for p in (base/'parts').glob('???/??.npz'))
    assert jobs==done,(len(jobs),len(done),list(set(jobs)-set(done))[:4],list(set(done)-set(jobs))[:4])
    assert sha(base/'protocol.md')==sha(HERE/('protocol.md' if mode=='main' else 'third_order_plan.md'))
    configs={p.stem:json.loads(p.read_text()) for p in (base/'logs').glob('*.json')}
    pilots=[json.loads((HERE/f'pilot{NODE}_{gpu}.json').read_text()) for gpu in range(2 if NODE==25 else 1)]
    for cfg in configs.values():
        assert sha(base/'protocol.md')==cfg['protocol']
        for src in ['settings8.py','start8.py','layout8.py','worker8.py']:
            assert sha(base/src)==cfg['shas'][src]
    for x in pilots[1:]:assert x['weights']==pilots[0]['weights']
    vals=[]
    anchors=[]
    for i,j in jobs:
        p=base/'parts'/f'{i:03}'/f'{j:02}.npz'
        with np.load(p,allow_pickle=False) as d:
            assert d['players'].tolist()==grid.matchup(i,j)
            assert int(d['seed'])==grid.seed0(i) and int(d['key'])==grid.KEY
            assert (int(d['node']),int(d['gpu']))==extra.device(i//6)
            log=configs[str(d['tag'])]
            assert i//6 in log['groups'][str(int(d['gpu']))]
            scores,ranks=d['scores'],d['ranks']
            assert scores.shape==ranks.shape==(25,4,4)
            assert np.array_equal(rebuild(scores),ranks)
            assert np.all(scores.sum(axis=-1)==100000)
            assert np.all(scores%100==0)
            compact=(scores//100).astype(np.int16)
            np.testing.assert_array_equal(compact.astype(np.int32)*100,scores)
            vals.append(compact)
            anchors.append((i,j,round(float(d['t0'])),round(float(d['t1'])),int(d['slot']),str(d['tag'])))
    config=dict(protocol=sha(base/'protocol.md'),node=NODE,grid=mode,groups=rows,
                anchors=anchors,pilots=pilots,configs=configs)
    tag=f'{mode}{NODE}'
    out=HERE/(tag+'.npz')
    # [group, permutation, focal policy, trio, wall, rotation, seat]
    block=np.asarray(vals).reshape(len(rows),6,len(grid.POL),len(grid.T),25,4,4)
    np.savez_compressed(out,groups=rows,key=grid.KEY,seed=grid.BASE,mode=mode,node=NODE,
                        weight_hashes=[pilots[0]['weights'][name] for name in (*grid.POL,*grid.OPP)],
                        scores100=block,protocol=sha(base/'protocol.md'))
    config['sha256']=sha(out)
    (HERE/(tag+'.json')).write_text(json.dumps(config,sort_keys=True)+'\n')
    print('valid',mode,NODE,block.shape,'matches',block.size//4,'file',out.name,sha(out))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['main','repeat'])
    pack(parser.parse_args().mode)
