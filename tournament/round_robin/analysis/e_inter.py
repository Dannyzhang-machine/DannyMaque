from base import *
# split-half covariance of pair residuals: unbiased estimate of true counter-play variance
iu=np.triu_indices(n,1)
def res(sel):
    M=wins(sel=sel); T=M+M.T; e=bt(M); return (M/np.where(T,T,1)-1/(1+10**((e[None]-e[:,None])/400)))[iu]*100
rng=np.random.default_rng(3); v=[]
for _ in range(25):
    h=rng.random(W)<.5; a,b=res(h),res(~h); v.append((a*b).mean())
v=np.mean(v); se=.415**2*2/np.sqrt(703)*1.0
print('true pair-residual variance (pp^2)',v,'approx se',se,'=> sd upper 95% (pp)',np.sqrt(max(v,0)+1.64*se))
lab=np.array([L.index(x.rsplit('_',1)[0]) if '_' in x and x.rsplit('_',1)[0] in L else -1 for x in N])
agg=np.isin(lab,[0,1,2]); con=np.isin(lab,[L.index(x) for x in('L+1','L+2','L+3')])
# line mean rank when all three others are aggressive-side vs conservative-side lines; and by count of aggressive minus conservative others
print('mean rank of each line by lean of the other three seats (aggr count - cons count <=-2 / -1..1 / >=2)')
ag=agg[q].astype(int); cn=con[q].astype(int); lean=(ag.sum(1)[:,None]-ag)-(cn.sum(1)[:,None]-cn)
for k,l in enumerate(L):
    s=lab[q]==k; print(l,' '.join(f'{mr[s&c].mean():.4f}±{mr[s&c].std()/c[s].sum()**.5:.4f}' for c in (lean<=-2,abs(lean)<=1,lean>=2)))
