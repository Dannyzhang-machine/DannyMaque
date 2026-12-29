"""Output paths, shared it240 statistics and noninteractive plotting."""

import os
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile
import uuid

from d1_data import OUTPUT, RULES, np


def output_dir(experiment):
    folder = OUTPUT / experiment
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except PermissionError:
        folder = RULES / "results_local" / experiment
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def it240_metrics(m, b, names, idx):
    focal = names.index("it240")
    others = [j for j in idx if j != focal]
    row = m[focal, others]
    column = m[others, focal]
    return dict(worst_row=float(row.min()), worst_opponents=[names[j] for j in others if m[focal,j] == row.min()],
                worst_row_ci95=np.quantile(b[:, focal, others].min(axis=1), [.025,.975]).tolist(),
                max_deviation=float(column.max()),
                max_deviators=[names[j] for j in others if m[j,focal] == column.max()])


@contextmanager
def plotting(folder):
    cache = folder / (".mpl-" + uuid.uuid4().hex)
    cache.mkdir()
    os.environ["MPLCONFIGDIR"] = str(Path(cache).resolve())
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot
    try:
        yield pyplot
    finally:
        shutil.rmtree(cache)
