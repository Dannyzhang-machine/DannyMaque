import os,sys,numpy as np,itertools
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0,str(HERE.parent)); import schedule as S
from elo import bt
Z=np.load(os.getenv('ELO_GAMES_NPZ', str(ROOT/'runs/round_robin/games.npz'))); seats=Z['seats'].astype(int); rank=Z['rank'].astype(int)
N=S.NAMES; n=39; W=len(seats)//4; ix={a:i for i,a in enumerate(N)}
q=seats[::4]                                   # wall -> 4 models
r4=rank.reshape(W,4,4)                         # rotation k: seat j holds q[(j+k)%4]
rk=np.stack([np.stack([r4[:,k,(m-k)%4] for k in range(4)],1) for m in range(4)],1)  # wall,model,rotation
s4=seats.reshape(W,4,4); assert all((s4[:,k,(m-k)%4]==q[:,m]).all() for m in range(4) for k in range(4))
P=list(itertools.permutations(range(4),2))
pa=np.stack([q[:,a] for a,b in P],1); pb=np.stack([q[:,b] for a,b in P],1)
pw=np.stack([(rk[:,a]<rk[:,b]).sum(1) for a,b in P],1)
idx=(pa*n+pb).ravel(); wv=pw.ravel().astype(float)
def wins(w=None,sel=None):
    v=wv if w is None else (pw*w[:,None]).ravel()
    if sel is not None: return np.bincount(idx.reshape(W,12)[sel].ravel(),v.reshape(W,12)[sel].ravel(),n*n).reshape(n,n)
    return np.bincount(idx,v,n*n).reshape(n,n)
def elo(M): e=bt(M); return 1500+e-e[ix['pi0']]
mr=rk.mean(2)+1; L=list(S.LINES)
