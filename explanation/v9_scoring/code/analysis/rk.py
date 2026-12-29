import numpy as np,glob,os,sys
def cat(a):
    if a<37: return 'D'
    return {37:'R',38:'C',39:'C',40:'C',41:'P',42:'K',43:'A',44:'Y',45:'N'}.get(a,'?')
tot={}
for d in sorted(glob.glob('runs/v9/L*')):
    fs=sorted(glob.glob(d+'/branch_ranks/*.npz'))[-6:]
    S=dict(n=0,tie=0,near=0,g=[],typ={},ntie={},gt={})
    for f in fs:
        z=np.load(f); q=z['q'].astype(float); c=z['cand']; p=z['p'].astype(float)
        v=np.isfinite(q)&(c>=0); use=v.sum(1)>=2
        q,c,p,v=q[use],c[use],p[use],v[use]
        pn=np.where(v,p,0); pn=pn/pn.sum(1,keepdims=True)
        qz=np.where(v,q,0); base=(pn*qz).sum(1,keepdims=True); adv=np.where(v,qz-base,0)
        spread=np.where(v,q,-9).max(1)-np.where(v,q,9).min(1)
        g=(np.where(v,p,0)*np.abs(adv)).sum(1)   # gradient weight proxy sum_c pi(c)|A(c)|
        S['n']+=len(q); S['tie']+=(spread<1e-6).sum(); S['near']+=(spread<0.005).sum(); S['g'].append(g)
        for i in range(len(q)):
            t=''.join(sorted(set(cat(int(a)) for a in c[i][v[i]])))
            S['typ'][t]=S['typ'].get(t,0)+1
            S['ntie'][t]=S['ntie'].get(t,0)+(spread[i]<1e-6)
            S['gt'][t]=S['gt'].get(t,0)+g[i]
    g=np.concatenate(S['g']); gs=np.sort(g)[::-1]; cs=np.cumsum(gs)/gs.sum()
    print(os.path.basename(d),'roots',S['n'],'exact_tie %.3f'%(S['tie']/S['n']),'spread<.005 %.3f'%(S['near']/S['n']),
          'top20%%roots->%.2f top50%%->%.2f of sum pi|A|'%(cs[int(.2*len(cs))],cs[int(.5*len(cs))]))
    for t,nn in sorted(S['typ'].items(),key=lambda x:-x[1])[:7]:
        print('   type %-4s share %.3f tie %.3f gshare %.3f'%(t,nn/S['n'],S['ntie'][t]/nn,S['gt'][t]/g.sum()))
