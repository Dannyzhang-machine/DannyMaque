import numpy as np,glob
f=[f for f in sorted(glob.glob('runs/v9/*/branch_ranks/*.npz')) if 'u' in np.load(f).files][-1]
z=np.load(f); u=z['u'].astype(np.float64); c=z['cand']; st=z['steps'].astype(float); p=z['p']
v=np.isfinite(u).all(2)&(c>=0); use=v.sum(1)>=2; u,c,st,v,p=u[use],c[use],st[use],v[use],p[use]
K=8; pn=np.where(v,p,0); pn/=pn.sum(1,keepdims=True)
def adv(uu):  # uu [n,C,k] -> A [n,C]
    q=np.where(v,uu.mean(2),0); return np.where(v,q-(pn*q).sum(1,keepdims=True),0)
w2=np.where(v,p,0)**2
cost_rk=np.where(v[:,:,None],st,0)              # per root/cand/seed steps
full=cost_rk.sum()
A=adv(u); m2=(w2*A**2).sum(1)                   # per-root second moment proxy
d=np.where(v[:,:,None],u-u[:,:1,:],0); tie=(np.abs(d)<1e-9).all(1)   # [n,K]
print(f'{f}: roots {len(u)}')
base=m2.mean()*1.0
for k0 in (1,2,4):
    t=tie[:,:k0].all(1)
    # unbiased roulette: if tied on first k0 seeds, continue with prob rho, then the remaining seeds' contribution is /rho
    # A = (sum_{first k0} + sum_rest)/K ; first part has zero advantage (all cands equal) -> A = A_rest*(K-k0)/K
    for rho in (1.0,0.5,0.25,0.1):
        m2r=np.where(t, m2/rho, m2)             # E[(X/rho)^2 * rho]=X^2/rho
        c_first=cost_rk[:,:,:k0].sum((1,2)); c_rest=cost_rk[:,:,k0:].sum((1,2))
        cost=np.where(t, c_first+rho*c_rest, c_first+c_rest).sum()
        print(f' k0={k0} rho={rho:<4}: cost {cost/full:.3f}  second-moment {m2r.mean()/base:.3f}  var*cost {cost/full*m2r.mean()/base:.3f}')
# fixed smaller k on same roots (for reference)
for k in (2,4):
    Ak=np.stack([adv(u[:,:,s:s+k]) for s in range(0,K,k)]); m2k=(w2[None]*Ak**2).sum(2).mean()
    print(f' k={k} same roots: cost {k/K:.2f} second-moment {m2k/base:.3f} var*cost {k/K*m2k/base:.3f}')
