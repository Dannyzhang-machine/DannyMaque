"""Make a small, anonymous seat-advantage snapshot from the existing project data."""
from pathlib import Path
import numpy as np
import json

here=Path(__file__).resolve().parent
paper=here.parents[2]/'paper'
data=paper/'data_summaries'
with np.load(paper/'analysis/contrasts.npz') as z:
    x=z['finish_counts'].astype(float)
    M=(x@(1.5-np.arange(4))/4).transpose(2,0,1)
with np.load(data/'20261205_final/F1_matrix_boot.npz') as z:
    v=z['V'].transpose(2,0,1)
    names=z['names']
with np.load(here/'lineups.npz') as d:
    ranks=d['ranks']
    Y=1.5-ranks[:48].mean(2)
    t=d['lineups'][:48].tolist()
for f,tag,vals in [('20261205_final','F2',Y[:,:300]),('20261206_H_overnight/H4_f2_extended','F2_new300_disjoint',Y[:,300:]),
                   ('20261206_H_overnight/H4_f2_extended','F2_600',Y)]:
    rows=json.loads((data/f/'summary.json').read_text(encoding='utf-8'))[tag]['per_lineup']
    assert t==[r['lineup'] for r in rows]
    np.testing.assert_allclose(vals.mean(1),[r['observed'] for r in rows])
orig=json.loads((data/'20261129_v2/D1/summary.json').read_text(encoding='utf-8'))
np.testing.assert_allclose(M.mean(0),orig['advantage'])
np.savez_compressed(here/'ratings_input.npz',strong=v,original=M,names=names,original_names=orig['names'])
print('Verified both mixed-table batches and the original field.')
