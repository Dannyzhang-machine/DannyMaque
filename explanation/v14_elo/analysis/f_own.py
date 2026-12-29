from base import *
import json
U={l:np.array(json.load(open(f'server_archives/20261222_v9/3090/configs/v9/{l}.json'))['utility']) for l in L}
cnt=np.stack([(rk==k).sum(2) for k in range(4)],2).astype(float); rng=np.random.default_rng(2)
def share(w):
    x=np.stack([np.bincount(q.ravel(),(cnt[:,:,k]*w[:,None]).ravel(),n) for k in range(4)],1); return x/x.sum(1,keepdims=True)
C=share(np.ones(W)); bs=np.array([share(rng.poisson(1,W)) for _ in range(80)])
print('utility x100 under the line\'s OWN rule: pi0, 50,100,150,200 ; gain 200 vs 50')
for l in L:
    I=[ix['pi0']]+[ix[f'{l}_{s:03d}'] for s in S.STEPS]; v=100*C[I]@U[l]; b=100*bs[:,I]@U[l]
    print(l,np.round(v,2),f'gain over pi0 {v[4]-v[0]:.2f}±{(b[:,4]-b[:,0]).std():.2f}, 200-50 {v[4]-v[1]:.2f}±{(b[:,4]-b[:,1]).std():.2f}')
