"""主循环赛 39 个策略，扣掉强弱后，同桌的激进、标准、保守三类对手谁多吃亏。口径同 v14_elo/analysis/j_cage.py，只把座位换成对手风格。python style_width.py"""
import os,sys; A=os.path.abspath(os.path.join(os.path.dirname(__file__),"../v14_elo/analysis")); sys.path.insert(0,A)
from base import *
D=np.zeros((W*4,n),np.float32)
for i in range(4):
    for j in range(4): D[np.arange(W)+i*W,q[:,j]]=1. if i==j else -1/3
y=mr.T.ravel()-2.5; s=np.linalg.lstsq((D.T@D).astype(float)+np.ones((n,n)),D.T@y,rcond=None)[0]; s-=s.mean()
Sq=s[q]; res=mr-(2.5+Sq-(Sq.sum(1,keepdims=True)-Sq)/3)      # wall, seat model
grp=np.array([0 if x.startswith(('L-3','L-2','L-1')) else 1 if x.startswith('L0') else 2 if x.startswith(('L+1','L+2','L+3')) else 3 for x in N]); print(np.bincount(grp))
def coords(kind):
    out=np.zeros((n,3)); se=np.zeros((n,3))
    for a in range(n):
        w,c=np.nonzero(q==a); X=np.zeros((len(w),3)); C=np.zeros((len(w),3))
        for k in (1,2,3):
            o=(c+k)%4; g=grp[q[w,o]] if kind=='style' else rng.integers(0,3,len(w)); ok=g<3
            np.add.at(X,(np.nonzero(ok)[0],g[ok]),res[w[ok],o[ok]]); np.add.at(C,(np.nonzero(ok)[0],g[ok]),1)
        m=X.sum(0)/C.sum(0); out[a]=m; se[a]=np.sqrt(((X-m*C)**2).sum(0))/C.sum(0)
    return out-out.mean(1,keepdims=True),se
rng=np.random.default_rng(0)
o,se=coords('style'); d=o-o.mean(0); sty=np.array([['aggr','std','cons','ext/other'][g] for g in grp])
print('style-based: max |dev| %.4f, mean se %.4f'%(abs(d).max(),se.mean()), 'max dist %.4f median %.4f'%(np.linalg.norm(d,axis=1).max(),np.median(np.linalg.norm(d,axis=1))))
nv=(se**2).mean(0).sum()*2/3; print('rms spread %.5f, expected from noise %.5f'%(np.sqrt((d**2).sum(1).mean()),np.sqrt(nv)))
# pooled focal groups -> do aggressive players hurt aggressive opponents more?
for g in range(4): print(['aggr','std','cons','ext'][g],'pooled mean',o[grp==g].mean(0).round(4),'se',(np.sqrt((se[grp==g]**2).sum(0))/(grp==g).sum()).round(4))
for l in ('L-3','L0_','L+3'): i=[k for k,x in enumerate(N) if x.startswith(l)]; print(l,o[i].mean(0).round(4),'se',(np.sqrt((se[i]**2).sum(0))/len(i)).round(4))
z=np.load(os.path.join(A,'cage_models.npz')); u=z['opp']; print('seat-based: max |dev| %.4f max dist %.4f rms %.5f'%(abs(u).max(),np.linalg.norm(u-u.mean(0),axis=1).max(),np.sqrt(((u-u.mean(0))**2).sum(1).mean())),'own range',np.ptp(z['own']))
