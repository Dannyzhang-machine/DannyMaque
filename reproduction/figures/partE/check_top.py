"""立体的顶有多平：离最高点 0.05、0.1 名处，水平截面最宽多少（名次坐标里的距离，与 v17 的"顶宽"同一思路）。"""
from pathlib import Path; import numpy as np; from scipy.spatial import ConvexHull; from render_boxes import xyz, UP
H = Path(__file__).resolve().parent; P = (0, .1, .2, .3, .4, .5, .55, .6, .65, .7, .8, .9, 1); t = np.arange(90) * np.pi / 90; U = np.array([np.cos(t), np.sin(t)])
for k in ('passive', 'seen', 'hidden'):
    for h in (.05, .1):
        o = []
        for p in P:
            X = xyz(np.load(H / f'boxes/{k}_{p:g}.npz')['body']); z = X[:, 2].max() - h * UP; e = ConvexHull(X).simplices; e = np.unique(np.sort(np.r_[e[:, :2], e[:, 1:], e[:, ::2]], 1), axis=0); a, b = X[e[:, 0]], X[e[:, 1]]; q = (a[:, 2] - z) * (b[:, 2] - z) < 0; a, b = a[q], b[q]; c = (a + (b - a) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None])[:, :2]; o.append(np.ptp(c @ U, axis=0).max())
        print(k, h, ' '.join(f'{p:g}:{x:.2f}' for p, x in zip(P, o)))
