from river_sweep import T,np,load,fields,grid
def data():
    source=np.load(T/'source_size.npz')
    n=source['size'];sel=source['select']
    totals=np.stack([np.load(T/f'level{k}.npz')['totals'] for k in range(6)])
    assert totals.shape==(6,len(grid),len(n),len(fields))
    assert np.isfinite(totals).all()
    avg=totals.sum(2)/n.sum()
    return n,sel,totals,avg
if __name__=='__main__':
    n,sel,z,a=data()
    print('N=',n.sum(),len(n))
    for i,gamma in enumerate(grid):
        if gamma==0 or (np.log2(gamma)*2)%1==0:
            print('%6.3f'%gamma, np.round(a[:3,i,:2].reshape(-1),2), np.round(a[3,i,:2],2))
    print('ref',a[0,0].round(3))
    for j,gamma in enumerate([1.,.8784098625183105,.7889037132263184]):
        print(j,a[j,np.searchsorted(grid,gamma)].round(4))
    np.savez_compressed(T/'means.npz',data=a,grid=grid)
