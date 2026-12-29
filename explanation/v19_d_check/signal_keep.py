# 用对手 i 的一半牌山量出的动作差距，拿到另一半牌山上，对手仍是 i 或换成 j，各剩多少（回归斜率）
import sys,numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
D=Path('explanation/runs/signal_v2'); M=['L-3','L-2','L-1','L0','L+1','L+2','L+3']; O=['冒险','普通','求稳','副露','门清']
def one(p):
    f=dict(np.load(p)); r=f['rank']; s=f['meta'][:,1]; q=-np.stack([r[i][...,x] for i,x in enumerate(s)]).astype('d'); c=np.zeros(q.shape[:2],bool)
    for i,m in enumerate(f['mask']): x=np.flatnonzero(m); c[i,:len(x)]=f['cand'][i,x]&~f['explore'][i,x]
    u=~f['audit'].astype(bool)&(c.sum(1)>1); q,c,w=q[u],c[u],f['weight'][u]; q=np.where(c[...,None,None],q,0); n=c.sum(1); q-=q.sum(1,keepdims=True)/n[:,None,None,None]; q*=c[...,None,None]; out=[]
    for k in (8,16):
        a,b=q[...,:k].mean(-1),q[...,16:16+k].mean(-1) if k==16 else q[...,16:].mean(-1); e=lambda x,y:np.einsum('n,nai,naj->ij',w/n,x,y); out+=[e(a,b),e(a,a)]
    return M.index(p.parent.name),int(p.stem),np.stack(out),len(w)
if __name__=='__main__':
    ps=[p for m in M for p in sorted(D.glob(f'**/{m}/[0-9]*.npz'))]; print('files',len(ps))
    R=list(ProcessPoolExecutor(10).map(one,ps,chunksize=16)); B=1+max(r[1] for r in R); T=np.zeros((B,4,5,5));
    for m,b,x,_ in R: T[b]+=x
    print('局面',sum(r[3] for r in R)); rng=np.random.default_rng(0); off=~np.eye(5,dtype=bool)
    def st(X):
        o=[]
        for k in (0,2): ab,aa=X[k],np.diag(X[k+1]); S=ab/aa[:,None]; o+=[np.diag(ab).sum()/aa.sum(),(ab.sum(1)-np.diag(ab)).sum()/4/aa.sum(),((ab.sum()-np.trace(ab))/4)/np.trace(ab),ab[2,0]/ab[2,2],ab[0,2]/ab[0,0],ab[3,4]/ab[3,3],ab[4,3]/ab[4,4]]
        return np.array(o)
    x=st(T.sum(0)); bs=np.array([st((T*rng.multinomial(B,[1/B]*B)[:,None,None,None]).sum(0)) for _ in range(2000)]); lo,hi=np.percentile(bs,[2.5,97.5],0)
    for k,t in enumerate(('8 副量出','16 副量出')):
        for j,l in enumerate(('新牌山同对手 剩','新牌山换对手 剩','换对手/同对手','求稳量→冒险评','冒险量→求稳评','副露量→门清评','门清量→副露评')): z=7*k+j; print(t,l,f'{x[z]:.3f} [{lo[z]:.3f}, {hi[z]:.3f}]')
