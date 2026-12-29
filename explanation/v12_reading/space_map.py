"""Rank decomposition, each exposed decision receives unit mass."""
from space_coverage import V,d,groups,W,np,pid
from hand_paths import O,load,json
from information_space import names
def run():
    f=np.load(V/'loss.npz')
    i=f['i']; k=f['c']; l=f['loc'];r=f['rank'].copy()
    # Summing over true claims, each unordered pair of actual claims contributes
    # exactly one earlier entry. Subtract them before averaging within a menu.
    r[:,:,0]-=(k-l)[:,None]/2
    r[:,:,1]-=1+(l-1)[:,None]/2
    rows,starts=np.unique(i,return_index=True)
    val=np.add.reduceat(r/k[:,None,None],starts,axis=0)
    assert val.min()>-1.e-8
    g=d.game[rows];t=d.t[rows];nt=d.nt[rows];num=f['n'][starts]
    assert len(rows)==99188 and nt.min()==1
    stats=[];ci=[];keys=[];draw=[]
    def add(key,m,tag=''):
        keys.append(tag+key)
        s=val[m].reshape(-1,6)
        gg=g[m]
        x=np.stack([np.bincount(gg,weights=z,minlength=W.shape[1]) for z in [np.ones(len(s)),(nt[m]>1),num[m],*s.T]],1)
        a=x.sum(0);z=W@x
        stats.append(np.r_[a[0],a[1:]/a[0]])
        draw.append(z[:,1:]/np.maximum(1,z[:,0:1]))
    for key,m in groups:
        add(key,m[rows])
    for nm,sub in [('multi',nt>1),('ten',num==10),('ten1',(num==10)&(nt==1)),('ten2',(num==10)&(nt>1)),('singlehit',k[starts]==1)]:
        for key,m in groups[16:20]:add(key,m[rows]&sub,nm)
    # The same observer and hand has several draws with an actual danger.
    for left,right in [(6,12),(9,14)]:
        for switch,ok in [('both',nt>0),('single',nt==1),('multiple',nt>1)]:
            p=pid[rows]
            x=np.flatnonzero((t==left)&ok);y=np.flatnonzero((t==right)&ok)
            both,a,b=np.intersect1d(p[x],p[y],return_indices=True)
            for u,z in [('a',x[a]),('b',y[b])]:add(str(left)+u,np.isin(np.arange(len(p)),z),switch)
    stats=np.array(stats);draw=np.array(draw)
    np.savez_compressed(V/'map.npz',keys=keys,stats=stats,draw=draw.astype('f'))
    for n,k in enumerate(keys):
        if n<16 or k.startswith(('quiet','declared','one')):continue
        print(k,int(stats[n,0]),np.round(stats[n,1:3],3),np.round(stats[n,3:].reshape(3,2).sum(1),3),np.round(stats[n,-2:],3))
    # A chronological example chosen for legibility and threat transitions, not model performance.
    for uid in load(O/'config.json')['source_ids']:
        with np.load(O/'raw'/('%05d.npz'%uid)) as z:
            ids=z['id'];th=z['pay']>0;ri=z['riichi'];ready=z['tenpai']
            for h in np.unique(ids[:,3]):
                for seat in range(4):
                    m=np.where((ids[:,3]==h)&(ids[:,2]==seat)&(ids[:,7]>0))[0]
                    if len(m)<13 or not (np.diff(ids[m,7])==1).all():continue
                    if not (th[m].any(2).sum(1)>=2).any() or not ri[m].any():continue
                    if not ((th[m].any((1,2)))&(ready[m].sum(1)==1)&~ri[m].any(1)).any():continue
                    record=[]
                    for a in m:
                        leg=np.flatnonzero(z['legal'][a])
                        if max(leg)>33:break
                        record.append(dict(t=int(ids[a,7]),c=leg.tolist(),played=int(ids[a,9]),
                            reach=ri[a].astype(int).tolist(),open=z['open_count'][a].tolist(),
                            ready=ready[a].astype(int).tolist(),hits=th[a][:,leg].astype(int).tolist(),
                            score=[z[tag+'_ron'][a][:,leg].tolist() for tag in names]))
                    if len(record)==len(m):
                        loc=dict(uid=int(uid),h=int(h),seat=seat,kyoku=ids[m[0],4:7].tolist(),rows=record)
                        (V/'case.json').write_text(json.dumps(loc,separators=(',',':')))
                        print(uid,h,seat,len(m));return
if __name__=='__main__':run()
