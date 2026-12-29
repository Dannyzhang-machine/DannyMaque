exec(open('bounds.py').read().split('out={}')[0])
def fit(m,idx):
    k=len(idx);P=[(i,j) for i in range(k) for j in range(k) if i!=j]
    A=np.zeros((len(P),k))
    for r,(i,j) in enumerate(P):A[r,i]=1;A[r,j]=-1
    H=A@np.linalg.pinv(A)
    sub=m[...,idx,:][...,:,idx]
    y=np.stack([sub[...,i,j] for i,j in P],-1)
    r=y-y@H.T
    return np.sqrt((r**2).mean(-1)),np.abs(r).max(-1)
D=B-M
for lab,idx in [("9",[k for k in range(10) if names[k]!="random"]),("7",[names.index(x) for x in ["it240","saint3","rl_v1","pi0","S42","Clone_Furo","Clone_Menzen"]])]:
    r,mx=fit(M,idx);nr,nm=fit(D,idx);br,bm=fit(B,idx)
    noise=np.mean(nr**2)
    bc=np.sqrt(np.clip(br**2-noise,0,None))
    print(lab,"rms %.4f max %.4f | null rms med %.4f p=%.3f | null max med %.4f p=%.3f | noise-corr rms %.4f upper95 %.4f | boot max upper95 %.4f"%(r,mx,np.median(nr),(nr>=r).mean(),np.median(nm),(nm>=mx).mean(),np.sqrt(max(r**2-noise,0)),np.quantile(bc,.975),np.quantile(bm,.975)))
