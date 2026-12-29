"""同 g_width，但把同一条线的四个时点合并，噪声小得多。换算到小游戏口径（三家都是 j）约乘 3。"""
from base import *
lab=np.array([L.index(x.rsplit('_',1)[0]) if '_' in x and x.rsplit('_',1)[0] in L else 8+list(S.REFS).index(x) for x in N])
def run(keep,tag):
    K=len(keep); mp=np.full(15,-1); mp[keep]=np.arange(K); g=mp[lab]; nb=60; blk=np.arange(W)%nb; s=np.zeros((nb,K,K)); c=np.zeros((nb,K,K))
    for i,j in P:
        a,b=g[q[:,i]],g[q[:,j]]; ok=(a>=0)&(b>=0)&(a!=b); np.add.at(s,(blk[ok],a[ok],b[ok]),mr[ok,i]); np.add.at(c,(blk[ok],a[ok],b[ok]),1)
    off=~np.eye(K,dtype=bool); ii,jj=np.nonzero(off); D=np.zeros((len(ii),2*K)); D[np.arange(len(ii)),ii]=1; D[np.arange(len(ii)),K+jj]=1; H=np.linalg.pinv(D); Q=np.eye(len(ii))-D@H
    Y=(s/np.maximum(c,1))[:,off]; R=Y@Q; df=len(ii)-2*K+1
    def u(R): t=R.sum(0); m=len(R); return ((t@t)-(R**2).sum())/(m*(m-1))/df      # 每个自由度的真方差
    v=u(R); jk=np.array([u(np.delete(R,b,0)) for b in range(nb)]); se=np.sqrt((nb-1)*jk.var()); k=H@Y.mean(0); r=np.ptp(k[:K])
    sg=lambda x:np.sign(x)*np.sqrt(abs(x)); print(f'{tag}: K={K} strength range {r:.4f} | table-specific sd {sg(v):+.5f}, 95% upper {np.sqrt(max(v+1.64*se,0)):.5f}, z={v/se:.1f} | /range {sg(v)/r:+.3f} upper {np.sqrt(max(v+1.64*se,0))/r:.3f} | x3: {3*sg(v)/r:+.3f} upper {3*np.sqrt(max(v+1.64*se,0))/r:.3f}')
    e=R.mean(0)*1000; M=np.zeros((K,K)); M[off]=e; print(np.round(M,1))
run(list(range(8)),'8 lines'); run([0,1,2,3,5,6,7],'7 theta lines')
