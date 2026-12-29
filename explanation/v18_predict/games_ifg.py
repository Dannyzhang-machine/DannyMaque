"""用 v17 的原始结果算 I、F、G（名次）。桌子取五张同质桌，打法取 5 风格 + 均衡 + 五桌的精确最优应对，所以 G 不漏打法，I、F 是下限。"""
import json, sys, numpy as np; from pathlib import Path; from scipy.stats import spearmanr
sys.stdout.reconfigure(encoding='utf-8'); H = Path('explanation/v17_nonlinear'); S = {r['rule']: r for r in json.load(open(H / 'summary.json'))}; R = {}
for f in sorted((H / 'results').glob('*.npz')):
    z = np.load(f); T = z['T']; half = T.shape[1] / 2; home = [int(np.flatnonzero((T == j).all(1))[0]) for j in range(5)]
    V = z['V'][:, home] * half; best = z['best'][home] * half; D = V[:, None] - V[None]            # D[b,a,t] = b 领先 a
    lead, loss = D[:, :, :, None], -D[:, :, None, :]; I = (lead + loss).max(); F = np.where(lead >= -1e-5, loss, -9).max(); g = best[None] - V[6:]   # g[s,t]
    q = np.sort((lead + loss).ravel()); R[f.stem] = dict(I=I, F=F, G=g.max(), Gm=g[~np.eye(5, dtype=bool)].mean(), Im=np.sqrt(((lead + loss)**2).mean()), dist=S[f.stem]['dist'], width=S[f.stem]['width'], hit=S[f.stem]['hit_eq'])
    assert g.max() <= F + 1e-4 and F <= I + 1e-4, f.stem
json.dump(R, open('explanation/v18_predict/games_ifg.json', 'w'), default=float, indent=0)
def show(p): print(f"{p:16s} I {R[p]['I']:.3f} F {R[p]['F']:.3f} G {R[p]['G']:.3f} | 平均 I {R[p]['Im']:.3f} G {R[p]['Gm']:.3f} | 圆点距离 {R[p]['dist']:.3f} 宽 {R[p]['width']:.2f} 打人 {R[p]['hit']:.0%}")
for pre in ('any', 'leader', 'safe0.3', 'safe0.7', 'D2', 'cost1', 'n3'): [show(k) for k in ['base'] + sorted((k for k in R if k.startswith(pre + '_p')), key=lambda k: float(k.split('_p')[1]))]; print()
[show(k) for k in R if k.startswith(('forced', 'deal', 'theta', 'N', 'prem', 'horizon')) and not k.startswith('thetahit')]
A = lambda k, ks: np.array([R[r][k] for r in ks]); ks = [k for k in R if not k.startswith('rev')]
print('\n全部', len(ks), {a: round(spearmanr(A(a, ks), A('G', ks))[0], 3) for a in ('I', 'F', 'width', 'dist')})
for nm, c in (('均衡不打人', lambda r: r['hit'] < .01), ('均衡会打人', lambda r: r['hit'] >= .01)):
    k2 = [k for k in ks if c(R[k])]; x = A('G', k2) / A('I', k2); print(nm, len(k2), 'I 范围', A('I', k2).min().round(3), A('I', k2).max().round(3), 'G 范围', A('G', k2).min().round(3), A('G', k2).max().round(3), 'G/I 中位与范围', np.round(np.percentile(x, [50, 0, 100]), 2), '距离最大', A('dist', k2).max().round(3), '相关 I-G', round(spearmanr(A('I', k2), A('G', k2))[0], 2))
