import json,sys,numpy as np; from pathlib import Path; from scipy.stats import spearmanr
H=Path(__file__).resolve().parent; harm=json.load(open(H.parent/'v11_rules/results/harm.json')); R={}
for sd in (0,1): R[sd]={p.stem:json.load(open(p)) for p in (H/f'results/arrow/s{sd}').glob('*.json')}
for sd,X in R.items():
    print('种子',sd,'规则',len(X)); K={c:[x for x in X if harm[x]['cls']==c] for c in ('no','multi')}
    for k in ('home_est_far','home_exact_far','cos','gain_est','gain_exact','null_exact','room_far'):
        print(f'  {k:15s}',*[f"{n}: " + '%.4f~%.4f 中位 %.4f'%(lambda a:(a.min(),a.max(),np.median(a)))(np.array([np.nanmean([q[k] for q in X[x]]) for x in K[c]])) for c,n in (('no','不能选'),('multi','能选'))],sep='  ')
    f=lambda k,Y:np.array([np.nanmean([q[k] for q in X[x]]) for x in Y]); A=K['no']+K['multi']; print('  秩相关 估计~精确余地 %.2f  精确主场~精确余地 %.2f 类内 %.2f %.2f'%tuple(spearmanr(f(a,Y),f('room_far',Y),nan_policy='omit')[0] for a,Y in (('home_est_far',A),('home_exact_far',A),('home_est_far',K['no']),('home_est_far',K['multi']))))
    print('  逐模型',*[f"{t:+d}: 不能选最大 {max(X[x][i]['home_est_far'] for x in K['no']):.3f} 能选最小 {min(X[x][i]['home_est_far'] for x in K['multi']):.3f}" for i,t in enumerate(range(-3,4))],sep=' | ')
X=R[0]; print(*[f"{x:20s}{harm[x]['cls']:6s} 估计主场 {np.mean([q['home_est_far'] for q in X[x]]):.4f} 精确 {np.mean([q['home_exact_far'] for q in X[x]]):.4f} 余地 {X[x][0]['room_far']:.3f} 余弦 {np.nanmean([q['cos'] for q in X[x]]):+.2f}" for x in sorted(X,key=lambda x:np.mean([q['home_est_far'] for q in X[x]]))],sep='\n')
