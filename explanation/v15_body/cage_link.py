"""形状占名次边界的比例（长度口径，事先定为主指标）与 v11 求胜群体表现的关系。群体数据与这里的计算互不相干。"""
import json, sys, numpy as np; from pathlib import Path; from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; harm = json.load(open(H.parent / 'v11_rules/results/harm.json')); R = []
for p in sorted((H / 'results/cage_all').glob('*.npz')):
    q = H.parent / f'v11_rules/results/sweep/{p.stem}.json'
    if not q.exists(): continue
    s = json.load(open(q)); d = np.load(p); n = int(d['n']); V = d['V']; V0 = V[:, 1:n].max(1) - V[:, 1:n].min(1) if n > 2 else V[:, 0] * 0
    top = V[:, 0] < (n + 1) / 2 + .001
    R.append((p.stem, harm[p.stem]['cls'], n, float(d['frac']), V0[top].max(initial=0), V[:, 0].max() - (n + 1) / 2, s['global_']['r2'], s['dependence']['all_top']['G']))
print('rules', len(R)); f = lambda a, i, j: round(spearmanr([r[i] for r in a], [r[j] for r in a])[0], 2)
A = [r for r in R if r[2] > 2]
for lab, a in (('n>=3', A), ('no choice', [r for r in A if r[1] == 'no']), ('choice', [r for r in A if r[1] == 'multi'])):
    print(lab, len(a), 'frac~R2', f(a, 3, 6), 'frac~G', f(a, 3, 7), '| freeharm~R2', f(a, 4, 6), '| depth~R2', f(a, 5, 6))
    x = np.array([r[3] for r in a]); print('   frac min/median/max', np.percentile(x, [0, 50, 100]).round(3))
if '-v' in sys.argv: [print(r[0], r[1], r[2], *np.round(r[3:], 3)) for r in sorted(R, key=lambda r: r[3])]
