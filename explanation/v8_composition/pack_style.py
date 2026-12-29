"""Descriptive behavior check using only the old D1/F1 tables with the same references.
This includes neither the new walls nor q_g1a. Run at the data source on node-a.
"""
from pathlib import Path
import json
import numpy as np
from layout8 import OPP,POL

HERE=Path(__file__).resolve().parent
ref=list(POL[:3])+['saint3','S42','MortalC']
paths=[HERE.parent/'v2/results/D1/parts',HERE.parent/'v4_final/results/F1/parts']
rows=[]
for focal in OPP:
    cells=[]
    for opp in ref:
        name=focal+'__'+opp
        folder=next(p/name for p in paths if (p/name).is_dir())
        source=[]
        for f in sorted(folder.glob('*.npz')):
            with np.load(f) as z:
                assert [z['style_keys'][k] for k in [9,6,0,4]]==['fuuros','riichis','horas','houjuus']
                assert z['style'].shape[1:]==(4,4,14)
                diag=z['style'][:,np.arange(4),np.arange(4),:][:,:,[9,6,0,4]]
                assert np.all(diag<=z['hands'][:,:,None])
                x=np.concatenate([z['hands'][:,:,None],diag],axis=-1).sum(1)
                source.append(np.c_[z['seeds'],x])
        v=np.concatenate(source)
        np.testing.assert_array_equal(v[:,0],2026112900+np.arange(200))
        cells.append(v[:,1:])
    rows.append(cells)
a=np.array(rows).transpose(2,0,1,3)
np.savez_compressed(HERE/'style.npz',totals=a,opponents=OPP,references=ref)
