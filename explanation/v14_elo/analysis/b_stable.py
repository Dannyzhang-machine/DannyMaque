from base import *
cyc=np.arange(W)//(W//4); Es=np.array([elo(wins(sel=cyc==c)) for c in range(4)])
print('corr of Elo between passes',np.round(np.corrcoef(Es),3)[np.triu_indices(4,1)])
from scipy.stats import spearmanr
print('spearman',np.round([spearmanr(Es[i],Es[j])[0] for i in range(4) for j in range(i)],3))
print('SD across passes, median',np.median(Es.std(0,ddof=1)))
M=wins(); T=M+M.T; e=bt(M); p=M/np.where(T,T,1); fit=1/(1+10**((e[None]-e[:,None])/400)); iu=np.triu_indices(n,1)
# empirical variance of the per-wall pair count
s2=np.bincount(idx,wv**2,n*n).reshape(n,n); K=T/4; mean=M/np.where(K,K,1); se=np.sqrt(np.maximum(s2/np.where(K,K,1)-mean**2,1e-9)/np.where(K,K,1))/4
z=((p-fit)/np.where(se>0,se,1))[iu]; print('pairs',len(z),'chi2',(z**2).sum(),'df',len(z)-38,'max|z|',abs(z).max(),'design effect',np.median((se**2*T/(p*(1-p)+1e-9))[iu]))
res=((p-fit)[iu]); print('residual sd %',100*res.std(),'expected from noise %',100*np.sqrt((se[iu]**2).mean()))
k=np.argsort(-abs(z))[:10]; print([(N[iu[0][a]],N[iu[1][a]],round(100*res[a],2),round(z[a],1)) for a in k])
# line cycles
lab=np.array([L.index(x.rsplit('_',1)[0]) if x.rsplit('_',1)[0] in L else -1 for x in N]); last=np.array([x.endswith('_200') for x in N])
def linemat(use):
    m=lab[pa]; k2=lab[pb]; ok=use[pa]&use[pb]&(m>=0)&(k2>=0)&(m!=k2); w=np.where(ok,pw,0).astype(float); t=ok*4.
    I=(np.where(ok,m,0)*8+np.where(ok,k2,0))
    A=np.bincount(I.ravel(),w.ravel(),64).reshape(8,8); D=np.bincount(I.ravel(),t.ravel(),64).reshape(8,8)
    pp=A/np.where(D,D,1); c=np.where(ok,w-pp[np.where(ok,m,0),np.where(ok,k2,0)]*4,0)
    v=np.bincount(I.ravel(),(c**2).ravel(),64).reshape(8,8); return pp,np.sqrt(v)/np.where(D,D,1),D
for nm,use in (('last',last),('all',lab>=0)):
    pp,se,D=linemat(use); print('\nline vs line lead %',nm,'games/pair',D[0,1],'se %',round(100*se[0,1],2)); print('      ',' '.join(f'{l:>5s}' for l in L))
    for i in range(8): print(f'{L[i]:5s}',' '.join('   . ' if i==j else f'{100*pp[i,j]:5.1f}' for j in range(8)))
    zz=np.where(se>0,(pp-.5)/np.where(se>0,se,1),0)
    b=bt(np.where(D>0,pp*D,0)); f=1/(1+10**((b[None]-b[:,None])/400)); u=np.triu_indices(8,1); c2=(((pp-f)/np.where(se>0,se,1))[u]**2).sum(); print('chi2 vs transitive fit',round(c2,1),'df',21)
    cy=[]
    for a,b1,c in itertools.permutations(range(8),3):
        if a==min(a,b1,c) and pp[a,b1]>.5 and pp[b1,c]>.5 and pp[c,a]>.5: cy.append((round(min(zz[a,b1],zz[b1,c],zz[c,a]),1),L[a],L[b1],L[c]))
    print('cycles (weakest-edge z)',sorted(cy,reverse=True))
# context
agg={'L-3','L-2','L-1'}; con={'L+1','L+2','L+3'}
g=np.array([1 if l>=0 and L[l] in agg else 2 if l>=0 and L[l] in con else 0 for l in lab])
def ctx(xs,ys,use):
    X=np.isin(lab,[L.index(a) for a in xs])&use; Y=np.isin(lab,[L.index(a) for a in ys])&use; out=[]
    for name,want in (('aggr',(1,1)),('mixed',None),('cons',(2,2))):
        d=[]
        for a,b in P:
            o=[k for k in range(4) if k not in(a,b)]; h=np.sort(g[q[:,o]],1); c=(h==[1,2]).all(1) if want is None else (h==want).all(1)
            s=X[q[:,a]]&Y[q[:,b]]&c; d.append(mr[s,b]-mr[s,a])
        d=np.concatenate(d); out.append(f'{name} {d.mean():+.4f}±{d.std()/len(d)**.5:.4f} (n={4*len(d)})')
    return ' | '.join(out)
print('\ncontext: rank advantage of first over second, by the other two at the table')
al=lab>=0; print('L-3,L-2 vs L+2,L+3 all :',ctx(['L-3','L-2'],['L+2','L+3'],al)); print('  last only (pair at 200):',ctx(['L-3','L-2'],['L+2','L+3'],last))
for a in ('L-3','L-2','L-1','L0'):
    for b in ('L+1','L+2','L+3'): print(f'{a} vs {b}:',ctx([a],[b],al))
