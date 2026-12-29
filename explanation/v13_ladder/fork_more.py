"""Descriptive checks on the finished continuations, written after the main result was seen. python fork_more.py"""
import json
import numpy as np
from ladder import OUT, save
from fork import PICKS, TIE_EV, TIE_RISK, TURNS

z = [np.load(p) for p in sorted((OUT / 'fork').glob('[0-9]*.npz'))]
R, S, F, C = [np.concatenate([a[k] for a in z]) for k in ('rows', 'score', 'flags', 'curve')]
col = {k: j for j, k in enumerate(z[0]['cols'])}; c = lambda k: R[:, col[k]]
print(list(col))
seat = c('seat').astype(int); n = len(R)
start = R[:, [col[f's{k}'] for k in range(4)]][np.arange(n), seat]
mine = np.take_along_axis(S, seat[:, None, None, None, None], 4)[..., 0] - start[:, None, None, None]
weight = c('differing') / np.minimum(c('differing'), PICKS)
_, wall = np.unique(c('wall'), return_inverse=True); W = wall.max() + 1
g = np.random.default_rng(13); boot = np.stack([np.bincount(g.integers(0, W, W), minlength=W) for _ in range(4000)])
def mean(v, m):
    a, b = np.bincount(wall, np.where(m, v, 0) * weight, W), np.bincount(wall, m * weight, W)
    return [round(float(a.sum() / b.sum()), 2), *np.round(np.percentile((boot @ a) / (boot @ b), [2.5, 97.5]), 2).tolist()]
def share(v, m):
    a, b = np.bincount(wall, np.where(m, v, 0) * weight, W), np.bincount(wall, v * weight, W)
    return [round(float(a.sum() / b.sum()), 3), *np.round(np.percentile((boot @ a) / (boot @ b), [2.5, 97.5]), 3).tolist()]
al = np.ones(n, bool)
tie = (abs(c('d_ev')) < TIE_EV) & (abs(c('d_risk')) < TIE_RISK)
adv = (mine[:, :, 0] - mine[:, :, 1]).mean(1)
res = dict(
    level={f'{a} tile, {b} goes on': mean(mine[:, :, t, k].mean(1), al) for t, a in enumerate(('black', 'rule')) for k, b in enumerate(('black', 'rule'))},
    going_on=mean((mine[..., 0] - mine[..., 1]).mean((1, 2)), al), going_on_tie=mean((mine[..., 0] - mine[..., 1]).mean((1, 2)), tie),
    tie_share_of_points=dict(black_goes_on=share(adv[:, 0], tie), rule_goes_on=share(adv[:, 1], tie), both=share(adv.mean(1), tie)),
    tie_share_of_loss=share(c('loss'), tie))
far = c('best_ev') <= 0
early = c('turn') if 'turn' in col else None
groups = {'tie, attack value is zero': tie & far, 'tie, attack value above zero': tie & ~far, 'other, zero': ~tie & far, 'other, above zero': ~tie & ~far}
threat = (c('riichi') > 0) | (c('open2') > 0)
groups |= {'tie quiet': tie & ~threat, 'tie threat': tie & threat}
for k, m in groups.items():
    res[k] = dict(share_of_positions=mean(m * 1., al)[0], loss_share=share(c('loss'), m)[0], black=mean(adv[:, 0], m), rule=mean(adv[:, 1], m), average=mean(adv.mean(1), m), difference=mean(adv[:, 0] - adv[:, 1], m))
res['average all'] = mean(adv.mean(1), al); res['average tie'] = mean(adv.mean(1), tie); res['average other'] = mean(adv.mean(1), ~tie)
# by the black box's own estimate of the loss
q = np.quantile(c('loss'), [0, .25, .5, .75, 1])
for i in range(4):
    m = (c('loss') >= q[i]) & (c('loss') <= q[i + 1])
    res[f'loss quarter {i + 1}'] = dict(loss=float(c('loss')[m].mean()), average=mean(adv.mean(1), m), tie=mean(adv.mean(1), m & tie), other=mean(adv.mean(1), m & ~tie))
# robustness: seeds halves, clipped points
for k, s in (('walls 1-2', slice(0, 2)), ('walls 3-4', slice(2, 4))):
    a = (mine[:, s, 0] - mine[:, s, 1]).mean(1); res['half ' + k] = [mean(a[:, 0], al), mean(a[:, 1], al), mean(a[:, 0] - a[:, 1], al)]
x = np.clip(mine, -8000, 8000); a = (x[:, :, 0] - x[:, :, 1]).mean(1)
res['clipped 8000'] = [mean(a[:, 0], al), mean(a[:, 1], al), mean(a[:, 0] - a[:, 1], al), 'tie', mean(a[:, 0], tie), mean(a[:, 1], tie), mean(a[:, 0] - a[:, 1], tie)]
# result of the hand: gain above 0 and loss below -3000 (deal-in or big tsumo), per cent
for k, v in dict(gained=mine > 0, lost_3000=mine <= -3000).items():
    d = 100. * (v[:, :, 0].astype(float) - v[:, :, 1]).mean(1); res[k] = {t: [mean(d[:, 0], m), mean(d[:, 1], m)] for t, m in dict(all=al, tie=tie).items()}
# shanten after k turns among hands alive under both tiles, black minus rule
for t, b in enumerate(('black', 'rule')):
    for j, k in enumerate(TURNS):
        m = tie & (C[:, j, :, t, 0] > 0).all(1) & np.isfinite(C[:, j, :, t, 1:3]).all((1, 2))
        res[f'tie alive in both, {b} goes on, turn {k}'] = dict(n=int(m.sum()), attack=mean(np.nan_to_num(C[:, j, 0, t, 1] - C[:, j, 1, t, 1]), m), shanten=mean(np.nan_to_num(C[:, j, 0, t, 2] - C[:, j, 1, t, 2]), m), calls=mean(np.nan_to_num(C[:, j, 0, t, 3] - C[:, j, 1, t, 3]), m), riichi=mean(100 * np.nan_to_num(C[:, j, 0, t, 4] - C[:, j, 1, t, 4]), m))
save(OUT / 'fork_more.json', res)
for k, v in res.items(): print(k, json.dumps(v))
