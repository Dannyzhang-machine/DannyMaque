"""Elo 的可加性在更大跨度上成立吗：A 的六人赛，含规则策略 SP-Open 与 L1。"""
import json,glob,os,numpy as np; from pathlib import Path; from elo import bt
W=np.zeros((6,6)); blocks={}
_RAW=Path(os.getenv('SIXWAY_RAW_DIR', Path(__file__).resolve().parents[3]/'runs/sixway_a_01/main/raw'))
for p in glob.glob(str(_RAW/'*.json')):
    d=json.load(open(p))
    for g,(s,w,r) in enumerate(zip(d['seats'],d['wall'],d['results'])):
        m=blocks.setdefault(str(w),np.zeros((6,6)))
        for x in range(4):
            for y in range(4):
                if r[1][x]<r[1][y]: m[s[x],s[y]]+=1
B=np.array(list(blocks.values())); W=B.sum(0); T=W+W.T; e=bt(W); f=1/(1+10**((e[None]-e[:,None])/400)); p=W/np.where(T,T,1); iu=np.triu_indices(6,1)
rng=np.random.default_rng(0); bs=[]
for _ in range(300):
    w=B[rng.integers(0,len(B),len(B))].sum(0); ee=bt(w); bs.append(((w/np.where(T,w+w.T,1))-1/(1+10**((ee[None]-ee[:,None])/400)))[iu])
bs=np.array(bs); r=(p-f)[iu]; c=np.cov(bs.T); print('n walls',len(B),'Elo',np.round(e-e[2],1)); print('residual pp',np.round(100*r,2)); print('se pp',np.round(100*bs.std(0),2)); ev=np.linalg.pinv(c,rcond=1e-3); print('chi2',r@ev@r,'df 10'); print('predicted spread pp',np.round(100*(f[iu]-.5),1))
