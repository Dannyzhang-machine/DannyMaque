# 额外探索的动作（模型几乎不考虑）相对首选差多少，换对手后变不变；并看合并全部动作的留存
import numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
D=Path('explanation/runs/signal_v2'); M=['L-3','L-2','L-1','L0','L+1','L+2','L+3']; O=['冒险','普通','求稳','副露','门清']
def one(p):
    f=dict(np.load(p)); r=f['rank']; s=f['meta'][:,1]; q=-np.stack([r[i][...,x] for i,x in enumerate(s)]).astype('d'); A=np.zeros((5,5)); B=np.zeros((5,5)); m=np.zeros(5); W=0; n=0; pos=np.zeros(5)
    for i,mk in enumerate(f['mask']):
        x=np.flatnonzero(mk); ex=f['explore'][i,x]&f['cand'][i,x]
        if not ex.any(): continue
        t=np.argmax(np.where(f['cand'][i,x]&~ex,f['prob'][i,x],-1))
        for z in np.flatnonzero(ex):
            d=q[i,z]-q[i,t]
            if not np.isfinite(d).all(): continue
            a,b=d[:,:16].mean(1),d[:,16:].mean(1); w=f['weight'][i]; A+=w*(np.outer(a,b)+np.outer(b,a))/2; m+=w*(a+b)/2; W+=w; n+=1
    return p.parent.name,int(p.stem),A,m,W,n
if __name__=='__main__':
    R=list(ProcessPoolExecutor(10).map(one,[p for m in M for p in sorted(D.glob(f'**/{m}/[0-9]*.npz'))],chunksize=16)); B=1+max(r[1] for r in R); T=np.zeros((B,25)); m=np.zeros((B,5)); W=np.zeros(B)
    for _,b,a,x,w,n in R: T[b]+=a.ravel(); m[b]+=x; W[b]+=w
    print('探索动作数',sum(r[5] for r in R)); rng=np.random.default_rng(0); P=[(i,j) for i in range(5) for j in range(i+1,5)]
    def st(w):
        X=(T*w[:,None]).sum(0).reshape(5,5)/(W@w); u=(m*w[:,None]).sum(0)/(W@w); Y=X-np.outer(u,u); s=np.sqrt(np.diag(X)); v=np.sqrt(np.maximum(np.diag(Y),1e-12)); return np.r_[np.mean([X[i,j]/s[i]/s[j] for i,j in P]),np.mean([Y[i,j]/v[i]/v[j] for i,j in P]),Y[0,2]/v[0]/v[2],Y[3,4]/v[3]/v[4],u,s.mean()]
    x=st(np.ones(B)); b=np.array([st(rng.multinomial(B,[1/B]*B).astype(float)) for _ in range(1000)]); lo,hi=np.nanpercentile(b,[2.5,97.5],0)
    for k,l in enumerate(['平均相关（含整体落后）','平均相关（去掉平均落后）','冒险×求稳（去平均）','副露×门清（去平均）',*[f'比首选平均差 {o}' for o in O],'差距均方根']): print(l,f'{x[k]:.4f} [{lo[k]:.4f}, {hi[k]:.4f}]')
