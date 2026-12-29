import numpy as np, json, os
R=os.environ['HOME']+'/mnt/DannyMaque/reproduction/data_summaries/20261129_v2'
SEED=2026112900;BOOT=10000
def focal(a): return a[:,np.arange(4),np.arange(4)]
def collect(base,opp,d,n=500):
    r,s=[],[]
    for st in range(0,n,10):
        with np.load(f"{R}/C3/parts/{base}__{opp}_{d:+.8g}/{st:04d}.npz") as p:
            assert np.array_equal(p["seeds"],np.arange(SEED+st,SEED+st+10))
            r.append(focal(p["ranks"])+1); s.append(focal(p["saint3"]))
    return np.concatenate(r).mean(1),np.concatenate(s).mean(1)
grid=[-3.,-2.,-1.,0.,4.,8.,12.]; z=3
W=np.random.default_rng(SEED).multinomial(500,np.full(500,1/500),size=BOOT).astype(float)/500
tables=["it240","S42","pi0","Clone_Furo","Clone_Menzen","sp_open"]
res={}
for metric,k,o in [("rank",0,-1),("saint3",1,1)]:
    regs=[];bregs=[];gains0=[]
    for t in tables:
        Y=np.stack([collect("it240",t,d)[k] for d in grid],1)
        P=o*(Y-Y[:,[z]])
        m=P.mean(0); regs.append(m.max()); bP=W@P
        bregs.append(bP.max(1))
    regs=np.array(regs);bregs=np.array(bregs)
    res[metric]=dict(per_table=dict(zip(tables,regs.round(4).tolist())),mean_regret=float(regs.mean()),
        boot95=np.quantile(bregs.mean(0),[.025,.975]).tolist())
print(json.dumps(res,indent=1))
