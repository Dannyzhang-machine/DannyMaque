"""不训练，直接比同一局面接不同对手时的动作好坏。只看概率不低于 .05 的前三个动作，减去候选平均。
两半牌山相乘去掉噪声。自比相关是同一对手两半牌山的原始相关（秤的精度），换对手相关已扣噪声，1 表示完全一致。按块重抽给 95% 区间。"""
import sys, glob, numpy as np
F=[{k:v for k,v in np.load(p).items()} for p in sorted(glob.glob(sys.argv[1]+'/*/[0-9]*.npz'))]; rng=np.random.default_rng(0); T='AZC'
def rows(f, all_=False, sel=None):
    s=f['meta'][:,1]; q=-np.stack([f['rank'][i,...,x] for i,x in enumerate(s)]).astype('d'); L=q.shape[1]; P=np.zeros((len(q),L))
    for i,m in enumerate(f['mask']): P[i,:m.sum()]=f['prob'][i][m]
    o=np.argsort(-P,1)[:,:3]; c=np.zeros_like(P,bool); np.put_along_axis(c,o,True,1); c&=P>=.05
    if 'cand' in f:
        c[:]=False
        for i,m in enumerate(f['mask']): c[i,:m.sum()]=f['cand'][i][m]
    assert all_ or np.isfinite(q[c]).all()
    if all_: c=np.isfinite(q[:,:,0,0])
    u=c.sum(1)>1
    if sel is not None: u&=sel(f)
    q,c,w=q[u],c[u],f['weight'][u]; q=np.where(c[...,None,None],q,0); q-=q.sum(1,keepdims=True)/c.sum(1)[:,None,None,None]; q*=c[...,None,None]; K=q.shape[3]; a,b=q[...,:K//2].mean(-1),q[...,K//2:].mean(-1); n=c.sum(1)
    e=lambda x,y,v:(v[:,None,None]*np.einsum('nai,naj->nij',x,y)/n[:,None,None]).sum(0); return np.stack([e(a,b,w),e(b,a,w)]).mean(0), (e(a,a,w)+e(b,b,w))/2, w.sum(), u.sum()
def st(R):
    X=sum(r[0] for r in R); V=sum(r[1] for r in R); W=sum(r[2] for r in R); X=(X+X.T)/2; d=np.diag(X); c=lambda i,j:X[i,j]/np.sqrt(max(d[i]*d[j],1e-12)); return np.array([np.mean(d/np.diag(V)),c(0,2),c(0,1),c(1,2),np.sqrt(max(d.mean(),0)/W),np.sqrt(max(d[0]+d[2]-2*X[0,2],0)/W)])
def show(nm,R):
    x=st(R); b=np.array([st([R[i] for i in rng.integers(0,len(R),len(R))]) for _ in range(2000)]); lo,hi=np.nanpercentile(b,[2.5,97.5],0); print(nm,'局面',sum(r[3] for r in R))
    for i,k in enumerate(('自比相关(半对半牌山)','冒险×求稳 相关','冒险×普通 相关','普通×求稳 相关','动作差别 名','换对手后的改变 名')): print(f'  {k:22s}{x[i]:.4f} [{lo[i]:.4f}, {hi[i]:.4f}]')
full=all((np.isfinite(f['rank']).all(-1).all((2,3)).sum(1)==f['mask'].sum(1)).all() for f in F)
if full: show('全部合法动作',[rows(f,True) for f in F])
show('主要动作',[rows(f) for f in F])
for t in T: show(f'  局面取自桌 {t}',[rows(f) for f in F if str(f['table'])==t])
pt=lambda f:f['prob'].max(1); show('  拿不准(最高概率<.6)',[rows(f,sel=lambda f:pt(f)<.6) for f in F]); show('  较有把握',[rows(f,sel=lambda f:pt(f)>=.6) for f in F])
cl=lambda f:f['mask'][:,38:].any(1); show('  只有打牌选择',[rows(f,sel=lambda f:~f['mask'][:,37:].any(1)) for f in F]); show('  可立直鸣牌和牌等',[rows(f,sel=lambda f:f['mask'][:,37:].any(1)) for f in F])
