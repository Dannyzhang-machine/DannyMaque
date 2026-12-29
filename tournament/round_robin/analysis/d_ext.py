from base import *
lab=np.array([L.index(x.rsplit('_',1)[0]) if '_' in x and x.rsplit('_',1)[0] in L else -1 for x in N])
A=ix['M-CQL'],ix['M-Unseen']; rng=np.random.default_rng(5)
def vs(o,w=None):
    M=wins(w); return 100*M[:,o]/np.maximum(M[:,o]+M[o],1)
bw=[rng.poisson(1,W).astype(float) for _ in range(80)]
MB=[wins(w) for w in bw]; M=wins()
def grp(M,I,O): a=M[np.ix_(I,O)].sum(); b=M[np.ix_(O,I)].sum(); return 100*a/(a+b)
rows={'pi0':[ix['pi0']],'rl_v1':[ix['rl_v1']],'it240':[ix['it240']],**{l+' it100-200':[ix[f'{l}_{s}'] for s in (100,150,200)] for l in L}}
for o in (('M-CQL',),('M-Unseen',),('M-CQL','M-Unseen'),('M-DQN','M-Deep')):
    O=[ix[x] for x in o]; print('ahead % of',o,{k:f'{grp(M,I,O):.2f}±{np.std([grp(m,I,O) for m in MB]):.2f}' for k,I in rows.items()})
E=elo(M); B=np.array([elo(m) for m in MB])
for a,b in [('it240','L0_200'),('it240','L-1_200'),('it240','M-CQL'),('L0_200','rl_v1'),('L0_200','M-CQL'),('L-1_200','M-CQL'),('L0_200','M-Unseen'),('L-2_200','L+1_200'),('L-1_200','L0_200'),('L0_200','L0_050'),('L+3_200','L+3_050')]:
    i,j=ix[a],ix[b]; print(f'{a}-{b} Elo {E[i]-E[j]:+.1f}±{(B[:,i]-B[:,j]).std():.2f}')
