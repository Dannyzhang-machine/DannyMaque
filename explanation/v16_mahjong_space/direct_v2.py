"""signal_v2 读数。与 direct.py 同一统计量，五种对手两两比较，逐模型与合并。
主要动作为概率不低于 .05 的全部动作，不含抽查局面与额外探索动作。抽查局面（模型很有把握，前两名动作）单列。
合并时各模型等权相加。七个模型用同一批牌山起点，所以按块号整体重抽。"""
import sys, glob, numpy as np
from pathlib import Path
D=Path(sys.argv[1]); M=[m for m in ('L-3','L-2','L-1','L0','L+1','L+2','L+3') if list(D.glob(f'**/{m}/[0-9]*.npz'))]; O=['冒险','普通','求稳','副露','门清']; rng=np.random.default_rng(0); P=[(i,j) for i in range(5) for j in range(i+1,5)]
def mats(f, audit):
    r=f['rank']; s=f['meta'][:,1]; q=-r[np.arange(len(r)),...,s].astype('d') if False else -np.stack([r[i][...,x] for i,x in enumerate(s)]).astype('d'); c=np.zeros(q.shape[:2],bool)
    for i,m in enumerate(f['mask']): x=np.flatnonzero(m); c[i,:len(x)]=(f['cand'][i,x]&~f['explore'][i,x])
    u=(f['audit']==audit)&(c.sum(1)>1); q,c,w=q[u],c[u],f['weight'][u]; assert np.isfinite(q[c]).all(); q=np.where(c[...,None,None],q,0); n=c.sum(1); q-=q.sum(1,keepdims=True)/n[:,None,None,None] if len(n) else 0; q*=c[...,None,None]; K=q.shape[3]; a,b=q[...,:K//2].mean(-1),q[...,K//2:].mean(-1)
    e=lambda x,y:np.einsum('n,nai,naj->ij',w/n,x,y); X=(e(a,b)+e(b,a))/2; return np.r_[X.ravel(),np.diag(e(a,a)+e(b,b))/2,w.sum(),u.sum()]
def st(v):
    X=v[...,:25].reshape(*v.shape[:-1],5,5); d=np.einsum('...ii->...i',X); s=np.sqrt(np.maximum(d,1e-12)); c=[X[...,i,j]/(s[...,i]*s[...,j]) for i,j in P]; ch=[np.sqrt(np.maximum(d[...,i]+d[...,j]-2*X[...,i,j],0)/v[...,30]) for i,j in P]; return np.stack([np.mean(d/v[...,25:30],-1),np.sqrt(np.maximum(d.mean(-1),0)/v[...,30]),np.mean(c,0),*c,*ch],-1)
def show(nm, T, brief=False):                                              # T: 模型 × 块 × 统计
    ok=np.isfinite(T[...,0]); Z=np.where(ok[...,None],T,0); tot=lambda w:sum((Z[m]*w[:,None]).sum(0)/max(Z[m,:,30].sum(),1e-9) for m in range(len(Z))); B=Z.shape[1]; x=st(tot(np.ones(B))); b=np.stack([st(sum(((rng.multinomial(B,[1/B]*B,1)[0][:,None]*Z[m]).sum(0)/Z[m,:,30].sum()) for m in range(1))) if len(Z)==1 else st(tot(rng.multinomial(B,[1/B]*B).astype(float))) for _ in range(2000)]); lo,hi=np.nanpercentile(b,[2.5,97.5],0); f=lambda k:f'{x[k]:.3f} [{lo[k]:.3f}, {hi[k]:.3f}]'
    print(f'{nm} 局面 {int(Z[...,31].sum())} | 平均相关 {f(2)} | 动作差别 {f(1)} 名 | 半对半 {x[0]:.2f}')
    if not brief: [print(f'    {O[i]}×{O[j]} 相关 {f(3+k)}  改变 {f(13+k)} 名') for k,(i,j) in enumerate(P)]
if __name__=='__main__':
    R={a:{} for a in (False,True)}
    for m in M:
        for p in sorted(D.glob(f'**/{m}/[0-9]*.npz')):
            f=dict(np.load(p)); assert int(f['errors'])==0
            for a in R: R[a][m,int(p.stem)]=mats(f,a)
    B=1+max(b for _,b in R[False]); T={a:np.full((len(M),B,32),np.nan) for a in R}
    for a in R:
        for (m,b),v in R[a].items(): T[a][M.index(m),b]=v
    print('模型',M,'每个模型块数',np.isfinite(T[False][...,0]).sum(1)); show('七个模型合并' if len(M)==7 else '合并',T[False])
    for i,m in enumerate(M): show(m,T[False][i:i+1],brief=len(M)>1)
    show('很有把握的局面（抽查）',T[True],brief=True)
