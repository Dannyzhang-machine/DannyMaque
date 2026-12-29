"""Coverage as the ranked fraction of a menu retained. Fractional boundary inclusion.
No score threshold uses a hidden label. Jointly resample whole matches.
"""
from information_space import V, np
from types import SimpleNamespace
def read(tag):return SimpleNamespace(**dict(np.load(V/(tag+'.npz'))))
d=read('idx')
grid=np.linspace(0,1,201)
groups=[('1–3',d.t<=3)]+[(str(i),d.t==i) for i in range(4,18)]+[('18+',d.t>=18)]
groups+= [('early',d.t<=6),('mid',(d.t>=7)&(d.t<=12)),('late',d.t>=13),('all',d.t>=1)]
# keys for within-hand and stratified checks
pid=(d.game.astype('i8')*100000+d.hand)*4+d.actor
def matched(turns):
    zz=[]
    for t in turns:
        keep=np.flatnonzero(d.t==t)
        _,ix=np.unique(pid[keep],return_index=True)
        zz.append(keep[ix])
    common=np.intersect1d(np.intersect1d(pid[zz[0]],pid[zz[1]]),pid[zz[2]])
    for t,ix in zip(turns,zz):groups.append(('same'+str(t),np.isin(pid,common)&np.isin(np.arange(len(pid)),ix)))
matched([4,9,14])
for tag,c in [('quiet',d.ri==0),('declared',d.ri>0),('solo',d.nt==1),('onequiet',(d.nt==1)&(d.ri==0)),('onerich',(d.nt==1)&(d.ri>0)),('sample',d.selected),('other',~d.selected)]:
    for stage,m in groups[16:20]:groups.append((tag+stage,c&m))
groups=[(k,m&(d.t>=1)) for k,m in groups]
rng=np.random.default_rng(20261222)
B=1500
W=np.zeros((B,1030))
for label in [True,False]:
    ii=np.unique(d.game[d.selected==label])
    W[:,ii]=rng.multinomial(len(ii),np.full(len(ii),1/len(ii)),size=B)
out=dict(grid=grid,keys=np.array([k for k,m in groups]))
def curve(n,lo,hi,w):
    # sum the piecewise-linear CDFs by unique endpoints
    keys=(n*110+lo)*110+hi
    totals=np.bincount(keys.astype(int),weights=w)
    keep=np.flatnonzero(totals)
    b=keep%110;a=(keep//110)%110;k=keep//12100
    return totals[keep]@np.clip((k[:,None]*grid-a[:,None])/(b-a)[:,None],0,1)/w.sum()
def compute(key,tag=None,unit=False):
    tag=tag or key
    x=read(key)
    ng=len(groups)
    stats=np.zeros((ng,7))
    cov=np.zeros((ng,4,len(grid)))
    bands=np.full((ng,5,3),np.nan)
    qs=np.zeros((ng,4,3))
    for z,(label,m) in enumerate(groups):
        ok=m[x.i]
        n=x.n[x.i[ok]].astype('i8')
        w=x.w[ok].astype(float)
        if unit:w/=x.cnt[x.i[ok]]
        stats[z]=[m.sum(),len(n),(x.cnt[m]>0).sum(),x.n[m].mean(),x.n[m].sum(),x.w[ok].sum(),w.sum()]
        if len(n)==0:continue
        lo=x.lo[:,ok].astype('i8');hi=x.hi[:,ok].astype('i8')
        c=x.cnt[x.i[ok]]
        for j in range(3):cov[z,j]=curve(n,lo[j],hi[j],w)
        cov[z,3]=curve(n,np.zeros(len(n),int),c,w)
        for j in range(4):qs[z,j]=np.interp([.5,.8,.9],cov[z,j],grid)
        if tag in ('tile','pair','wait','sum','nonown','known','points','equal') and z<23:
            # Integrated list width E[relative rank], half credit in ties.
            g=d.game[x.i[ok]]
            mat=np.column_stack([np.bincount(g,weights=ww,minlength=1030) for ww in
                [w,*((lo+hi)*.5/n*w)]])
            a=W@mat
            b=a[:,1:]/np.maximum(1.e-12,a[:,:1])
            s=np.c_[b,b[:,0]-b[:,1],b[:,1]-b[:,2]]
            obs=mat.sum(0);v=obs[1:]/obs[0]
            bands[z,:,0]=np.r_[v,v[0]-v[1],v[1]-v[2]]
            bands[z,:,1:]=np.quantile(s,[.025,.975],axis=0).T
    out[tag+'_stats']=stats;out[tag+'_cov']=cov;out[tag+'_bands']=bands;out[tag+'_q']=qs
    print(tag,'share for 80% early/mid/late',qs[16:19,:,1].round(3).tolist(), 'width',bands[19,:,0].round(4))
if __name__=='__main__':
    for key in ['seat','wait','pair','nonown','known','tile','sum','points']:compute(key)
    compute('pair','equal',True)
    np.savez_compressed(V/'coverage.npz',**out)
