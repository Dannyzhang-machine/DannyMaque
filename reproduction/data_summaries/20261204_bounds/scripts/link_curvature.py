# Saturating-link test for the D1 matrix (run where scipy is available).
# Input: D1_matrix_boot.npz (M = 10x10 directed 1v3 placement advantage, B = 2000 wall-bootstrap replicates).
import numpy as np
from scipy.optimize import least_squares
d=np.load('D1_matrix_boot.npz')
M,B,names=d['M'],d['B'],list(d['names'])
def fitlink(m,idx,link):
    k=len(idx);P=[(i,j) for i in range(k) for j in range(k) if i!=j]
    y=np.array([m[idx[i],idx[j]] for i,j in P])
    f=lambda th:np.array([link(th[k]*(th[i]-th[j])) for i,j in P])-y
    return least_squares(f,np.r_[np.linspace(-.1,.1,k),1.0]).fun
lin=lambda z:z; tanh=lambda z:1.5*np.tanh(z/1.5)
sets={"all10":list(range(10)),"nonrandom9":[k for k in range(10) if names[k]!="random"],
      "strong7":[names.index(x) for x in ["it240","saint3","rl_v1","pi0","S42","Clone_Furo","Clone_Menzen"]]}
for lab,idx in sets.items():
    for nm,link in (("linear",lin),("tanh",tanh)):
        r=fitlink(M,idx,link); print(lab,nm,"rms %.4f max %.4f"%(np.sqrt((r**2).mean()),np.abs(r).max()))
