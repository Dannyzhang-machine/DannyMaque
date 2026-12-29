"""39 个模型在"四家平均顺位"坐标里的位置：焦点模型坐一席，其余三席是循环赛里的其他模型；用可加模型扣掉对手自身强弱。误差按牌山聚类。"""
from base import *
r=rank+1.; m=mr.reshape(-1);
# 可加强度：rank_i = 2.5 + s_i - 同桌其余三家 s 的均值
A=np.zeros((n,n)); b=np.zeros(n); Q=np.repeat(q,1,0)
D=np.zeros((W*4,n),np.float32)
R=rk.mean(2)+1
for i in range(4):
    for j in range(4): D[np.arange(W)+i*W,q[:,j]]=1. if i==j else -1/3
y=R.T.ravel()-2.5; s=np.linalg.lstsq((D.T@D).astype(float)+np.ones((n,n)),D.T@y,rcond=None)[0]; s-=s.mean()
def pred(row): return 2.5+row-(row.sum(1,keepdims=True)-row)/3
S_=s[seats]; res=r-pred(S_)                                       # 每席残差
out=np.zeros((n,3)); se=np.zeros((n,3))
wall=np.arange(len(seats))//4
for a in range(n):
    X=np.zeros((W,3)); c=np.zeros(W,bool)
    for k0 in range(4):
        g=np.where(seats[:,k0]==a)[0]
        for k in (1,2,3): X[wall[g],k-1]+=res[g,(k0+k)%4]/4
        c[wall[g]]=True
    X=X[c]; X=X-X.mean(1,keepdims=True); out[a]=X.mean(0); se[a]=X.std(0)/np.sqrt(len(X))
own=2.5+s*39/38
print('model own | next across prev (残差, 名) se');
for a in range(n): print(f"{N[a]:9s} {own[a]:.4f} | {out[a].round(4)} | {se[a].round(4)}")
print('相对座位最大偏差',abs(out).max(),'去掉共同部分后',abs(out-out.mean(0)).max(),'chi2/df',(((out-out.mean(0))/se)**2).sum()*2/3/(2*(n-1)))
np.savez('cage_models.npz',own=own,opp=out,se=se,s=s)
