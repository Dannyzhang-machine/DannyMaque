"""Account for every point of the measured difference by the immediate
ron label of the common attack-only reference. No conditioning during play."""
from river_match import *
from river_sweep import fields
def run():
    print('matched on checked attack; pair order 01 12 02',flush=True)
    out={}
    for block in (0,3):
        curves=[]
        # positive losses and corresponding event frequencies (per decision)
        for u in range(block,block+3):
            means=avg(z[u].transpose(1,0,2)[:,:,[0,1,11,12,7,6,9,10,8]])
            curves.append(np.stack([match(means,b,0) for b in range(40,101)],1))
        results={}
        c=np.stack(curves,axis=1)
        diffs=[]
        for j,k in [(0,1),(1,2),(0,2)]:
            diff=c[:,j]-c[:,k];diffs.append(diff)
            assert np.allclose(diff[:,:,1],diff[:,:,2]+diff[:,:,3])
            assert np.allclose(diff[:,:,6],-diff[:,:,7])
        mat=np.stack(diffs,axis=1)
        band=mat[:,:,:,2:4];sd=band[1:].std(0,ddof=1)
        q95=np.quantile(np.max(np.abs((band[1:]-band[0])/sd),axis=(1,2,3)),.95)
        for name,h in zip(['01','12','02'],diffs):
            item={}
            for j,k in enumerate(['loss','initial_danger','initial_safe','rescued_old_minus_new','new_ron','cost_on_bad','cost_on_safe','nonscored']):
                part=h[:,:,j+1]
                item[k]=dict(curve=part[0].tolist(),change=ci(part[:,-1]-part[:,0]),
                 mean=ci(part.mean(1)),first=ci(part[:,0]),last=ci(part[:,-1]))
                if j in [1,2]:
                    item[k]['sim_lower']=(part[0]-q95*part[1:].std(0,ddof=1)).tolist()
            item['fraction']=dict(first=ci(h[:,0,3]/h[:,0,1]),last=ci(h[:,-1,3]/h[:,-1,1]))
            print(block,name,'change',*[np.round(item[u]['change'],3) for u in ['loss','initial_danger','initial_safe']])
            print('components',*[np.round(item[u]['mean'],3) for u in ['initial_danger','initial_safe']])
            results[name]=item
        results['ratios']=c[0].tolist()
        results['sim_q']=float(q95)
        out['base' if not block else 'control']=results
    # Independently verify earlier reported action sequences at the archived weights.
    v=np.load(V/'paired.npz')['results']
    acts=[]
    for j in range(3):
        f=np.load(T/f'level{j}.npz')['actions']
        assert (f[0]==0).all() and f.shape==(len(grid),437899)
        acts.append(f[np.searchsorted(grid,[1.,.8784098625183105,.7889037132263184][j])])
    for j,k in [(0,1),(0,2),(1,2)]:
        assert np.array_equal(acts[j]!=acts[k],v[:,1,j,7]!=v[:,1,k,7])
    out['verified']=True
    (T/'decomposition.json').write_text(json.dumps(out,indent=1,allow_nan=False))
if __name__=='__main__':run()
