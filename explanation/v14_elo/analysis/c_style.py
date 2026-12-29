from base import *
import json
st=Z['stats']; rd=Z['rounds'][:,0]; f=seats.ravel(); s=st.reshape(-1,14).astype(float); rr=np.repeat(rd,4)
H=np.bincount(f,rr,n); g=lambda k:np.bincount(f,s[:,k],n)
D=dict(win=g(0)/H,deal=g(4)/H,riichi=g(6)/H,call=g(9)/H,winpt=g(3)/g(0),losspt=g(5)/g(4),dama=g(12)/H)
C=np.stack([np.bincount(f,rank.ravel()==k,n) for k in range(4)],1); C=C/C.sum(1,keepdims=True)
E=elo(wins()); print('model      Elo   win deal riichi call  winpt losspt | 1st 2nd 3rd 4th')
for i,x in enumerate(N): print(f'{x:9s} {E[i]:7.1f} {100*D["win"][i]:5.2f} {100*D["deal"][i]:5.2f} {100*D["riichi"][i]:5.2f} {100*D["call"][i]:5.2f} {D["winpt"][i]:6.0f} {D["losspt"][i]:6.0f} | '+' '.join(f'{100*c:5.2f}' for c in C[i]))
U={}
for l in L: U[l]=json.load(open(f'server_archives/20261222_v9/3090/configs/v9/{l}.json'))['utility']
G=np.array([[ix[f'{l}_{t:03d}'] for t in S.STEPS] for l in L]); th=[l for l in L if l!='L0b']; A=np.array([U[l] for l in th])
# per-wall bootstrap of placement shares
cnt=np.stack([(rk==k).sum(2) for k in range(4)],2).astype(float); rng=np.random.default_rng(2)
def share(w):
    x=np.stack([np.bincount(q.ravel(),(cnt[:,:,k]*w[:,None]).ravel(),n) for k in range(4)],1); return x/x.sum(1,keepdims=True)
bs=np.array([share(rng.poisson(1,W)) for _ in range(100)])
for nm,T in (('last 200',G[:,3:]),('its 100-200',G[:,1:]),('all four',G)):
    print(f'\nscoring rule (rows) x line (cols), utility x100, {nm}; * best line'); print('      ',' '.join(f'{l:>6s}' for l in L),'  best, gap to 2nd ± se, runner-up')
    c=C[T].mean(1); b=bs[:,T].mean(2)
    for a,l in zip(A,th):
        v=100*c@a; o=np.argsort(-v); e=100*(b[:,o[0]]-b[:,o[1]])@a; own=L.index(l); eo=100*(b[:,o[0]]-b[:,own])@a
        print(f'{l:5s} ',' '.join(f'{x:6.2f}' for x in v),f'  {L[o[0]]} {v[o[0]]-v[o[1]]:.2f}±{e.std():.2f} {L[o[1]]}; own line behind by {v[o[0]]-v[own]:.2f}±{eo.std():.2f}')
np.savez('style.npz',C=C,E=E,**D)
