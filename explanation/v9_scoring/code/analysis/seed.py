import numpy as np,glob,sys
fs=[f for f in sorted(glob.glob('runs/v9/*/branch_ranks/*.npz')) if 'u' in np.load(f).files]
print('files',fs)
for f in fs:
    z=np.load(f); u=z['u'].astype(np.float64); c=z['cand']; st=z['steps']; p=z['p']
    v=np.isfinite(u).all(2)&(c>=0); use=v.sum(1)>=2; u,c,st,v,p=u[use],c[use],st[use],v[use],p[use]
    turn=z['turn'][use] if 'turn' in z.files else None; sh=z['shanten'][use] if 'shanten' in z.files else None
    K=u.shape[2]; n=len(u)
    d=np.where(v[:,:,None],u-u[:,:1,:],0.)           # paired diff vs cand0, per seed
    eq=(np.abs(d)<1e-9)|(~v[:,:,None])
    tie_k=eq.all(1)                                    # [n,K]: all cands equal on seed k
    tie_all=tie_k.all(1)
    cost=np.where(v[:,:,None],st,0).sum((1,2)).astype(float)
    print(f'roots {n}  K {K}  steps/rollout {st[st>=0].mean():.1f}')
    print(f' exact tie all seeds: roots {tie_all.mean():.3f}  cost share {cost[tie_all].sum()/cost.sum():.3f}')
    for k0 in (1,2,3,4):
        t0=tie_k[:,:k0].all(1)
        print(f' tie on first {k0}: roots {t0.mean():.3f} cost {cost[t0].sum()/cost.sum():.3f}  P(tie all | first) {tie_all[t0].mean():.3f}  frac seeds tied in rest {tie_k[t0][:,k0:].mean():.3f}')
    print(' per-seed tie rate', tie_k.mean().round(3))
    # gradient term per root: g = sum_c p_c A_c ; A relative to policy baseline. signal/noise
    pn=np.where(v,p,0); pn=pn/pn.sum(1,keepdims=True)
    A_k=np.where(v[:,:,None],u-(pn[:,:,None]*np.where(v[:,:,None],u,0)).sum(1,keepdims=True),0) # per seed advantages
    A=A_k.mean(2)
    w=np.where(v,p,0)
    # per-root scalar proxy: weighted |A| ; decompose variance of A_c estimates
    within=A_k.var(2,ddof=1)/K           # noise var of the K-mean per (root,cand)
    tot=A.var(0) if False else None
    m=v.copy(); m[:,0]&=True
    Avals=A[v]; noise=within[v]
    print(f' A: mean sq {np.mean(Avals**2):.3e}  noise var (k={K}) {noise.mean():.3e}  => signal sq {np.mean(Avals**2)-noise.mean():.3e}  SNR(k=8) {(np.mean(Avals**2)-noise.mean())/noise.mean():.3f}')
    if turn is not None:
        for lo,hi in ((0,6),(6,12),(12,30)):
            s=(turn>=lo)&(turn<hi)
            if s.sum()==0: continue
            print(f'  turn {lo}-{hi}: roots {s.mean():.2f} tie_all {tie_all[s].mean():.3f} steps/rollout {cost[s].sum()/max(1,(v[s].sum()*K)):.1f} sig {np.mean(A[s][v[s]]**2)-within[s][v[s]].mean():.2e} noise {within[s][v[s]].mean():.2e}')
        for shv in range(0,5):
            s=sh==shv
            if s.sum()==0: continue
            print(f'  shanten {shv}: roots {s.mean():.2f} tie_all {tie_all[s].mean():.3f} cost {cost[s].sum()/cost.sum():.2f} sig {np.mean(A[s][v[s]]**2)-within[s][v[s]].mean():.2e} noise {within[s][v[s]].mean():.2e}')
