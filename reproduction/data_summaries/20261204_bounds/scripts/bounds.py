import numpy as np, json, itertools, sys
R='/'.join([__import__('os').environ['HOME'],'mnt/DannyMaque/reproduction/data_summaries/20261129_v2'])
SEED=2026112900; BOOT=10000
def focal(a): return a[:,np.arange(4),np.arange(4)]
def collect(stage,base,opp,d,n):
    suf="" if stage=="D1" else f"_{d:+.8g}"
    rank=[]
    for s in range(0,n,10):
        with np.load(f"{R}/{stage}/parts/{base}__{opp}{suf}/{s:04d}.npz") as p:
            assert np.array_equal(p["seeds"],np.arange(SEED+s,SEED+s+10))
            rank.append(focal(p["ranks"])+1)
    return np.concatenate(rank)  # (n,4)
W=np.random.default_rng(SEED).multinomial(200,np.full(200,1/200),size=BOOT).astype(float)/200
names=json.load(open(f"{R}/D1/summary.json"))["names"]; n=len(names)
V=np.empty((n,n,200))
for i,a in enumerate(names):
    for j,b in enumerate(names):
        V[i,j]=2.5-collect("D1",a,b,0.,200).mean(1)
M=V.mean(2); print("check it240 vs S42",M[0,4])
B=np.einsum('bs,ijs->bij',W,V)
def single_res(m,idx):
    m=m[...,idx,:][...,:,idx]; k=len(idx)
    grand=m.mean(axis=(-1,-2),keepdims=True)
    row=m.mean(-1,keepdims=True)-grand; col=m.mean(-2,keepdims=True)-grand
    s=(row[...,0]-col[...,0,:])/2
    single=grand+s[...,:,None]-s[...,None,:]
    r=m-single
    off=~np.eye(k,dtype=bool)
    r=r[...,off]
    return np.sqrt((r**2).mean(-1)), np.abs(r).max(-1), r
out={}
# per-cell sampling SE
se=np.sqrt(V.var(2,ddof=1)/200)
for lab,idx in [("all10",list(range(10))),("nonrandom9",[k for k in range(10) if names[k]!="random"]),
                ("strong7",[names.index(x) for x in ["it240","saint3","rl_v1","pi0","S42","Clone_Furo","Clone_Menzen"]])]:
    rms,mx,r=single_res(M,idx); brms,bmx,br=single_res(B,idx)
    sub=se[np.ix_(idx,idx)][~np.eye(len(idx),dtype=bool)]
    noise_ms=(sub**2).mean()
    corr=np.sqrt(max(rms**2-noise_ms,0))
    # noise-corrected bootstrap
    bcorr=np.sqrt(np.clip(brms**2-noise_ms,0,None))
    out[lab]=dict(k_rms=float(rms),k_max=float(mx),k_rms_boot95=[float(x) for x in np.quantile(brms,[.025,.975])],
      k_max_boot95=[float(x) for x in np.quantile(bmx,[.025,.975])],mean_cell_se=float(np.sqrt(noise_ms)),
      k_rms_noise_corrected=float(corr),k_rms_nc_upper95=float(np.quantile(bcorr,.975)),
      spread=float(np.ptp(M[np.ix_(idx,idx)].mean(1))))
# deviators vs 3x it240: column 0, rows !=0
col=V[:,0,:]; dev=[(names[i],float(M[i,0]),[float(x) for x in np.quantile(B[:,i,0],[.025,.975])]) for i in range(1,n)]
dev.sort(key=lambda x:-x[1]); out["deviators_vs_it240"]=dev[:4]
bmaxdev=B[:,1:7,0].max(1)  # strong deviators
out["max_strong_deviator_upper95"]=float(np.quantile(bmaxdev,.975))
# simple max over each upper CI
out["max_individual_upper95"]=max(d[2][1] for d in dev)
print(json.dumps(out,indent=1))
# Null simulation: true interaction zero, cell noise from per-cell SE, resampled via wall bootstrap residuals
rng=np.random.default_rng(1)
for lab,idx in [("nonrandom9",[k for k in range(10) if names[k]!="random"]),("strong7",[names.index(x) for x in ["it240","saint3","rl_v1","pi0","S42","Clone_Furo","Clone_Menzen"]])]:
    rms,mx,_=single_res(M,idx)
    # null: centered bootstrap deviations (B-M) carry the real noise structure incl. correlations
    D=B-M
    nrms,nmx,_=single_res(D,idx)
    print(lab,"obs rms %.4f max %.4f | null rms median %.4f 95%% %.4f | null max median %.4f 95%% %.4f | p_rms %.3f p_max %.3f"%(rms,mx,np.median(nrms),np.quantile(nrms,.95),np.median(nmx),np.quantile(nmx,.95),(nrms>=rms).mean(),(nmx>=mx).mean()))
