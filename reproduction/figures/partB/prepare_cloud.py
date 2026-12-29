import numpy as np,sys
z=np.load(sys.argv[1]); p=z['p'][:,1]; u=z['u'][:,:2]; r=np.random.default_rng(20261223); w=r.permutation(np.flatnonzero((p>=.0005)&(p<.5))); c=np.digitize(p[w],np.linspace(0,.5,101))-1; o=np.argsort(c,kind='stable'); n=np.bincount(c,minlength=100); K=450; print('smallest bin',n.min())
g=np.concatenate([q[:K] for q in np.split(w[o],np.cumsum(n)[:-1])]); g=r.permutation(g); s=u[g,0,0]-u[g,1,0]; o=u[g,0,0]-u[g,1,1]
np.savez_compressed('reproduction/figures/partB/cloud.npz',p=p[g].astype(np.float32),same=s,other=o); print(len(g),'outside',(np.abs(s)>.6).mean(),(np.abs(o)>.6).mean())
