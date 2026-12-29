import numpy as np, glob, os, sys
R={}
for f in glob.glob(sys.argv[1]+'/*.npz'):
    k,p=os.path.basename(f)[:-4].split('_'); z=np.load(f); m=z['x'].mean((0,1))[-1]; R.setdefault(k,[]).append((float(p),float(z['cost'].mean()),float(m[0]/m[1]),float(z['start_gap'])))
print(sum(map(len,R.values())),'格'); o={}
for k,v in R.items():
    v=np.array(sorted(v)); print(k,[(a,round(b,4),round(c,3)) for a,b,c,_ in v],'起点差',v[:,3].max().round(4))
    for th in (.03,.05,.1):
        i=np.flatnonzero(v[:,1]>=th)
        if len(i) and i[0]: j=i[0]; w=(th-v[j-1,1])/(v[j,1]-v[j-1,1]); o.setdefault(th,{})[k]=(round(v[j-1,0]+w*(v[j,0]-v[j-1,0]),3),round(v[j-1,2]+w*(v[j,2]-v[j-1,2]),3))
for th in o: print('代价到',th,'名：(概率, 价格)',o[th])
