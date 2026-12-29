import json,numpy as np; from pathlib import Path; from scipy.stats import spearmanr
H=Path(__file__).resolve().parents[1]; harm=json.load(open(H.parent/'v11_rules/results/harm.json')); X={p.stem:json.load(open(p)) for p in (H/'archive/results/ratio').glob('*.json')}; R={k:json.load(open(H/f'results/cross/{k}.json')) for k in X}; print('规则',len(X))
for l in 'EP':
    k=[x for x in X if harm[x]['cls']!='n2']; no=[x for x in k if harm[x]['cls']=='no']; mu=[x for x in k if harm[x]['cls']=='multi']
    for s,t in (('ratio','real'),('ratio_home','home_real'),('rms_D','home_real'),('total_D','home_real')):
        f=lambda K:(np.array([X[x][l][s] for x in K]),np.array([R[x][l][t] for x in K])); a,b=f(no),f(mu); print(l,s,'不能选 %.4f~%.4f 中位 %.4f'%(a[0].min(),a[0].max(),np.median(a[0])),'能选 %.4f~%.4f 中位 %.4f'%(b[0].min(),b[0].max(),np.median(b[0])),'| 秩相关 全部 %.2f 类内 %.2f %.2f'%tuple(spearmanr(*z)[0] for z in (f(k),a,b)))
