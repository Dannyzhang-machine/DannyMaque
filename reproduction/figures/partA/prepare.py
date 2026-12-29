"""Collect the hands of panel a from the forked continuations.  python reproduction/figures/partA/prepare.py  (writes hands.npz)"""
import contextlib, io, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent


def data():
    sys.path.insert(0, str(HERE.parents[2] / 'explanation/v13_ladder'))
    with contextlib.redirect_stdout(io.StringIO()):
        from swaps_threat import paid, won, quiet, ri, own, c
    out = {}; turn = np.repeat(c('turn')[:, None], 4, 1) + 1              # draws made / 4, from one
    for s, k in (('quiet', quiet), ('riichi', ri)):
        for e, v in (('win', won), ('deal', paid)):
            for q, who in enumerate(('deep', 'rule')):
                m = v[:, :, q, 1] & ~v[:, :, 1 - q, 1] & k[:, None]; out[f'{s}_{e}_{who}'] = own[:, :, q, 1][m]; out[f'{s}_{e}_{who}_turn'] = turn[m]; print(s, e, who, m.sum(), np.percentile(abs(out[f'{s}_{e}_{who}']), [0, 5, 50, 95, 100]))
    np.savez_compressed(HERE / 'hands.npz', **out)


data()
