"""规则算出的宽和厚，能不能预测求胜策略群体的表现。主指标先定：h=0.03 的厚度，对 R²（一个实力分能解释多少成绩）。群体数据来自 v11 的 sweep，与这里的计算互不相干。"""
import json, glob, os, sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; harm = json.load(open(H.parents[1] / 'v11_rules/results/harm.json')); rk = lambda x: np.argsort(np.argsort(np.round(x, 6))).astype(float); R = []
for p in sorted((H / 'results/curves32').glob('*.json')):
    c = json.load(open(p)); q = H.parents[1] / f'v11_rules/results/sweep/{p.stem}.json'
    if not q.exists(): continue
    s = json.load(open(q)); d = lambda h: int(np.argmin(abs(np.array(c['h']) - h)))
    R.append(dict(n=p.stem, cls=harm[p.stem]['cls'], T1=c['target'][d(.01)], T=c['target'][d(.03)], W=(c['safe'][d(.03)] + c['risky'][d(.03)]) / 2, r2=s['global_']['r2'], G=s['dependence']['all_top']['G'], width=s['global_']['width']))
A = [r for r in R if r['cls'] != 'n2']; print('rules', len(R), 'three or more players', len(A))
co = lambda a, x, y: np.corrcoef(rk(np.array([r[x] for r in a])), rk(np.array([r[y] for r in a])))[0, 1]
for lab, a in (('n>=3', A), ('no choice', [r for r in A if r['cls'] == 'no']), ('choice', [r for r in A if r['cls'] == 'multi'])):
    print(lab, len(a), {f'{x}~{y}': round(co(a, x, y), 2) for x in ('T', 'W') for y in ('r2', 'G', 'width')})
for c in ('n2', 'no', 'multi'):
    a = [r for r in R if r['cls'] == c]; f = lambda k: np.round(np.percentile([r[k] for r in a], [0, 50, 100]), 3); print(c, len(a), 'T', f('T'), 'W', f('W'), 'R2', f('r2'), 'G', f('G'))
if '-v' in sys.argv: [print(r['n'], r['cls'], *(round(r[k], 3) for k in ('T', 'W', 'r2', 'G'))) for r in sorted(A, key=lambda r: r['T'])]
