"""七个模型 × 十对对手，各自的相关与整体重抽区间。python direct_v2_pairs.py DIR"""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
A=sys.argv[:]; from direct_v2 import mats, st, P, O
def one(m):
    X=[]
    for p in sorted((Path(A[1])/m).glob('[0-9]*.npz')): X.append(mats(dict(np.load(p)),False))
    X=np.array(X); r=np.random.default_rng(0); f=lambda w:st((X*w[:,None]).sum(0)/(X[:,30]*w).sum()); x=f(np.ones(len(X))); b=np.array([f(r.multinomial(len(X),[1/len(X)]*len(X))) for _ in range(2000)]); return m,x[3:13],*np.nanpercentile(b[:,3:13],[2.5,97.5],0)
if __name__=='__main__':
    R=[(a[k],l[k],h[k],m,O[i]+'×'+O[j]) for m,a,l,h in ProcessPoolExecutor(4).map(one,['L-3','L-2','L-1','L0','L+1','L+2','L+3']) for k,(i,j) in enumerate(P)]
    [print(f'{m} {o} {a:.3f} [{l:.3f}, {h:.3f}]') for a,l,h,m,o in sorted(R)]
