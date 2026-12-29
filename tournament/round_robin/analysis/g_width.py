"""麻将在"克制"意义上有多宽。T[i,j]=j 在场时 i 的平均名次，去掉行列效应后剩下的就是与具体同桌有关的部分。两半独立数据的乘积去掉噪声。"""
from base import *
z=np.load('style.npz'); X=np.stack([z['win'],z['deal'],z['riichi'],z['call'],z['winpt'],z['losspt'],z['dama']],1); X=(X-X.mean(0))
OFF=~np.eye(n,dtype=bool); E=elo(wins())
def tab(w):
    a=np.concatenate([q[:,i] for i,j in P]); b=np.concatenate([q[:,j] for i,j in P]); v=np.concatenate([mr[:,i]*w for i,j in P]); ww=np.tile(w,12)
    I=a*n+b; return np.bincount(I,v,n*n).reshape(n,n),np.bincount(I,ww,n*n).reshape(n,n)
ii,jj=np.nonzero(OFF); D=np.zeros((len(ii),2*n)); D[np.arange(len(ii)),ii]=1; D[np.arange(len(ii)),n+jj]=1; H=np.linalg.pinv(D)
def resid(w):
    s,c=tab(w); y=(s/np.where(c,c,1))[OFF]; k=H@y; return y-D@k,k
rng=np.random.default_rng(0); full,k=resid(np.ones(W)); a=k[:n]-k[:n].mean()
v=[]
for _ in range(20):
    h=rng.random(W)<.5; v.append((resid(h*1.)[0]*resid(~h*1.)[0]).mean())
nul=full.std()**2; se=2*nul/np.sqrt(len(ii)/2)   # 每半噪声方差约为 2 倍
print('strength sd (rank)',a.std(),'range',np.ptp(a)); print('table-specific var',np.mean(v),'approx se',se,'sd point',np.sqrt(max(np.mean(v),0)),'95% upper',np.sqrt(max(np.mean(v)+1.64*se,0)),'upper/range',np.sqrt(max(np.mean(v)+1.64*se,0))/np.ptp(a))
# structured: aggressive x aggressive
s=X[:,1]/X[:,1].std();
def slope(w):
    r=resid(w)[0]; x=(s[ii]*s[jj]); x=x-D@(H@x); return (r*x).sum()/(x*x).sum()
b=slope(np.ones(W)); bb=[slope(rng.poisson(1,W).astype(float)) for _ in range(40)]; print('style x style slope (rank per sd*sd)',b,'±',np.std(bb))
# dimension of aggregate style
Y=X/X.std(0); lines=np.array([i for i in range(n) if N[i][0]=='L']); C=np.linalg.svd(Y[lines]-Y[lines].mean(0),compute_uv=False)**2; print('PCA share, 32 line snapshots',np.round(C/C.sum(),3))
u=np.linalg.svd(Y[lines]-Y[lines].mean(0),full_matrices=False); print('PC1 load',np.round(u[2][0],2),'PC2',np.round(u[2][1],2),'(win deal riichi call winpt losspt dama)')
for lo in (1485,1495,1500,1505): m=lines[E[lines]>=lo]; print('Elo>=',lo,'n',len(m),'deal-in range %',100*np.ptp(z['deal'][m]),'riichi range %',100*np.ptp(z['riichi'][m]))
th=np.arange(-3,4); L7=[l for l in L if l!='L0b']; y=np.array([np.mean([E[ix[f'{l}_{t:03d}']] for t in S.STEPS]) for l in L7]); print('Elo by theta',y.round(1),'quad fit',np.polyfit(th,y,2).round(2),'resid',(y-np.polyval(np.polyfit(th,y,2),th)).round(1))
