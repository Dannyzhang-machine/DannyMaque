import json,sys,numpy as np
from math import erf
sys.stdout.reconfigure(encoding='utf-8')
def bt(W,it=60):
    n=len(W);N=W+W.T;b=np.zeros(n)
    for _ in range(it):
        P=1/(1+np.exp(b[None]-b[:,None])); g=(W-N*P).sum(1); H=N*P*(1-P); np.fill_diagonal(H,0)
        A=np.diag(H.sum(1))-H+1/n; b+=np.linalg.solve(A,g); b-=b.mean()
    return b*400/np.log(10)
