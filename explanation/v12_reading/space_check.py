"""Independent count of negative-positive inversions. Read raw queries directly."""
from hand_paths import *
from space_coverage import V
s=np.load(V/'map.npz')
res=[];ix=0
for u in load(O/'config.json')['source_ids']:
    with np.load(O/'raw'/('%05d.npz'%u)) as f:
        z=f['id'];leg=f['legal'][:,:34].copy(); pay=f['pay'][:,:,:34]>0
        for k,b in enumerate([4,13,22]):
            leg[:,b]|=f['legal'][:,34+k]
            pay[:,:,b]|=f['pay'][:,:,34+k]>0
        m,t,a=np.nonzero(pay)
        if not len(m):continue
        denom=pay.sum((1,2))
        nothit=~pay[m]&leg[m,None,:]
        other=np.arange(3)[None,:,None]!=t[:,None,None]
        allscores=[]
        for l in ['L0','L0_bag','L1']:
            p=f[l+'_ron'][:,:,:34]
            dif=p[m]-p[m,t,a][:,None,None]
            err=((dif>0)+.5*(dif==0))*nothit
            allscores.extend([(err*other).sum((1,2)),(err*~other).sum((1,2))])
        j,startidx=np.unique(m,return_index=True)
        x=np.add.reduceat(np.array(allscores).T,startidx,axis=0)/denom[j,None]
        res.append(np.c_[z[j,7],f['tenpai'][j].sum(1),leg[j].sum(1),x])
x=np.vstack(res)
t=x[:,0]
for k,mask in [('early',(t>=1)&(t<=6)),('mid',(t>=7)&(t<=12)),('late',t>=13),('all',t>0)]:
    r=s['stats'][list(s['keys']).index(k)]
    assert mask.sum()==r[0]
    np.testing.assert_allclose(x[mask,3:].mean(0),r[3:],rtol=1e-10)
    print(k,mask.sum(),x[mask,3:].mean(0))
print('Direct verification passed.')
