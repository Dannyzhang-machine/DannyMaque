"""Stress checks using the same positions across readers at every weight.
Stricter definitions of a safe reference and restrictions on search support."""
from river_sweep import V,T,np,grid,O,load,sha,fields
from river_scan import data
from pathlib import Path
import json
def compute():
    n,sel,totals,mean=data()
    params=load(O/'config.json')
    chk=load(O/'sha256.json')
    verified=load(V/'run_verified.json')
    rows=[]
    for g,u in enumerate(params['source_ids']):
        name='%05d.npz'%u
        assert sha(O/'raw'/name)==chk[name] and sha(V/'raw'/name)==verified['files'][g]['sha256']
        with np.load(O/'raw'/name) as d, np.load(V/'raw'/name) as a:
            ok=~d['fallback'];ev=d['ev'][ok].astype(float);leg=d['legal'][ok];win=d['win'][ok]
            order=np.lexsort((-win.astype(float),-np.where(leg,ev,-np.inf)),axis=1)[:,:14]
            ii=np.arange(len(ev))[:,None]
            base=np.r_[np.arange(34),4,13,22]
            real=a['hid'][:,base].astype(float);pay=d['pay'][ok].sum(1)
            top=(ev==ev[ii,order[:,:1]])&leg
            every_safe=~((pay>0)&top).any(1)
            audited=real[ii,order]
            gap=np.max(np.where(leg,real,-np.inf),axis=1)[:,None]-audited
            loss=pay[ii,order]
            searched=a['searched'][:,base][ii,order]>0
            rows.append((gap,loss,searched,every_safe,top.sum(1)==1,leg[ii,order]))
    cost,bill,support,all_safe,unique,allowed=[np.concatenate(z) for z in zip(*rows)]
    N=len(cost);i=np.arange(N)
    valid=np.ones(N,bool)
    prof=[]
    for j in range(3):
        ids=np.load(T/f'level{j}.npz')['actions']
        assert ids.shape==(len(grid),N)
        prof.append(ids)
        for k in range(len(grid)):
            assert allowed[i,ids[k]].all()
            valid&=support[i,ids[k]]
    safe=bill[:,0]==0
    rows={}
    for name,mask in [('whole',np.ones(N,bool)),('searched_everywhere',valid),('unique',unique)]:
        vals=[]
        for j in range(3):
            path=[]
            for act in prof[j]:
                L=bill[i,act]
                C=cost[i,act]
                path.append([x[mask].mean() for x in (C,L,L*safe,L*all_safe,L*safe*unique)])
            vals.append(path)
        v=np.array(vals)
        if name=='whole':
            np.testing.assert_allclose(v[:,:,:2],mean[:3,:,:2])
            np.testing.assert_allclose(v[:,:,2],mean[:3,:,12])
        def point(path,c):
            k=int(np.argmax(path[:,0]>=c))
            assert k>0 and path[k,0]>=c
            w=(c-path[k-1,0])/(path[k,0]-path[k-1,0])
            return (1-w)*path[k-1]+w*path[k]
        print(name,mask.sum(),v[:,0,0],v[:,-1,0])
        costs=[q for q in range(40,101) if v[:,0,0].max()<q<v[:,-1,0].min()]
        est=np.array([[point(h,q) for q in costs] for h in v])
        if costs:
            print(costs[0],costs[-1],'min step gains',np.min(-np.diff(est[:,:,1],axis=0),axis=1))
            print('delta at endpoints',np.round((est[0]-est[2])[[0,-1]],3))
        rows[name]=dict(n=int(mask.sum()),target=costs,data=est.tolist())
    rows['sha']=sha(Path(__file__))
    (T/'support.json').write_text(json.dumps(rows,indent=1))
if __name__=='__main__':compute()
