from base import *
E=elo(wins()); rng=np.random.default_rng(1); B=np.array([elo(wins(rng.poisson(1,W).astype(float))) for _ in range(200)])
R=np.bincount(q.ravel(),mr.ravel(),n)/np.bincount(q.ravel(),minlength=n)
for i in np.argsort(-E): print(f'{N[i]:9s} Elo {E[i]:7.1f} ±{B[:,i].std():.2f}  rank {R[i]:.4f}')
print('corr rank',np.corrcoef(E,R)[0,1]); a,b=np.polyfit(R,E,1); print('Elo per 0.01 rank',a*.01)
print('typical SE of a difference of two models',np.median([(B[:,i]-B[:,j]).std() for i in range(20) for j in range(i)]))
print('LINES by time 50/100/150/200, mean')
G=np.array([[ix[f'{l}_{s:03d}'] for s in S.STEPS] for l in L])
for l,g in zip(L,G): print(f'{l:4s}',np.round(E[g],1),f'mean {E[g].mean():.1f} ±{B[:,g].mean(1).std():.2f}')
LM=B[:,G].mean(2);
print('diff of line means, adjacent (and L0-L0b)')
for a,b in [('L0','L0b'),('L-3','L-2'),('L-2','L-1'),('L-1','L0'),('L0','L+1'),('L+1','L+2'),('L+2','L+3')]:
    i,j=L.index(a),L.index(b); print(f'{a}-{b}: mean {E[G[i]].mean()-E[G[j]].mean():+.1f} ±{(LM[:,i]-LM[:,j]).std():.2f}; last {E[G[i,3]]-E[G[j,3]]:+.1f} ±{(B[:,G[i,3]]-B[:,G[j,3]]).std():.2f}')
np.savez('elo.npz',E=E,B=B,R=R)
# best vs rest
top=np.argmax(E); print('P(best)',{N[i]:round((B.argmax(1)==i).mean(),2) for i in np.unique(B.argmax(1))})
for x in ('pi0','rl_v1','it240','M-DQN','M-Deep','M-CQL','M-Unseen'):
    i=ix[x]; print(x,'head-to-head with last its (lead %):',{l:round(100*wins_all[G[k,3],i]/(wins_all[G[k,3],i]+wins_all[i,G[k,3]]),1) for k,l in enumerate(L)} if (wins_all:=wins()) is not None else '')
