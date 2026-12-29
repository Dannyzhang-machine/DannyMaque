import json,numpy as np; from pathlib import Path; from scipy.stats import spearmanr
R=[json.load(open(p))|dict(n=p.stem) for p in (Path(__file__).resolve().parent/'results/lines').glob('*.json')]; print('规则',len(R),'麻将同一统计量：跨度 0.077–0.078，8 条线点估计约 0，上限 1.8%；7 条线点估计 0.8%，上限 2.4%')
for c in ('no','multi'): a=[r for r in R if r['cls']==c]; s=np.array([r['share'] for r in a])*100; print(c,len(a),'与同桌有关 %.1f%%~%.1f%% 中位 %.1f%%'%(s.min(),s.max(),np.median(s)),'跨度 %.3f~%.3f'%(min(r['range'] for r in a),max(r['range'] for r in a)))
f=lambda a,k:round(spearmanr([r[k] for r in a],[r['real'] for r in a])[0],2)
for l,a in (('全部',R),('不能选',[r for r in R if r['cls']=='no']),('能选',[r for r in R if r['cls']=='multi'])): print(l,'与真实针对价值的秩相关：占比',f(a,'share'),'绝对大小',f(a,'sd'))
for t in (.018,.024): a=[r for r in R if r['share']<=t]; print('占比≤%.1f%%'%(100*t),len(a),'其中能选打谁',sum(r['cls']=='multi' for r in a),'真实针对价值最大 %.3f'%max([r['real'] for r in a],default=0))
print(*[f"{r['n']} {r['cls']} {100*r['share']:.1f}% {1000*r['sd']:.1f}e-3 real {r['real']:.3f}" for r in sorted(R,key=lambda r:r['share'])],sep='\n')
