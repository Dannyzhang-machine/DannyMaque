exec(open('k3.py').read().split('D=B-M')[0])
D=B-M
idx=list(range(10)); r,mx=fit(M,idx); nr,_=fit(D,idx); br,_=fit(B,idx); noise=np.mean(nr**2)
print("all10 rms %.4f max %.4f nc %.4f up %.4f"%(r,mx,np.sqrt(max(r**2-noise,0)),np.quantile(np.sqrt(np.clip(br**2-noise,0,None)),.975)))
