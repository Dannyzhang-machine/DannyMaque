from reading_map_raw import out,load,json,np,sha,Path
from scipy.ndimage import gaussian_filter
def create():
    raw=dict(np.load(out/'all.npz'))
    fields=['n','risk','t','truth','ri','sh']
    series=[np.ones(len(raw['g'])),raw['risk'], raw['t'],raw['truth'],raw['ri'],raw['sh']]
    for m in ['fixed','matched','safe']:
        for key in ['change','push','pure','loss','cost']:
            for i in range(3):
                fields.append(m+'_'+key+str(i));series.append(raw[fields[-1]])
        for i in (1,2):
            for j in range(i):
                gain=raw[m+'_loss'+str(j)]+raw[m+'_cost'+str(j)]-raw[m+'_loss'+str(i)]-raw[m+'_cost'+str(i)]
                fields.extend([m+'_gain'+str(j)+str(i),m+'_abs'+str(j)+str(i)])
                series.extend([gain,abs(gain)])
    fields.extend(['isbad','topgap','solid'])
    series.extend([raw['truth']>0,raw['gap'],np.ones(len(raw['g']))])
    data=np.stack(series,1)
    for tag in ['closest','extreme','threshold','best','gap','turn']:
        if tag in ('closest','extreme','threshold'): x=raw[tag+'_x'];y=raw[tag+'_y']
        if tag=='best':x=raw['best'];y=raw['risk']
        if tag=='gap':x=raw['gap'];y=raw['meanr']
        if tag=='turn':x=raw['best'];y=raw['t']
        xs=80 if tag not in ('closest','gap') else 35
        ys=80 if tag not in ('closest','gap') else 35
        if tag=='turn':ys=100
        sx=np.arcsinh(x/xs);sy=np.arcsinh(y/ys)
        X=np.linspace(0,np.arcsinh(6000/xs),121)
        Y=np.linspace(np.arcsinh((-750 if tag=='closest' else 0)/ys),np.arcsinh(2000/ys),121) if tag!='turn' else np.linspace(0,np.arcsinh(20/ys),81)
        ix=np.rint((sx-X[0])/(X[1]-X[0])).astype(int)
        iy=np.rint((sy-Y[0])/(Y[1]-Y[0])).astype(int)
        ok=(ix<len(X))&(iy>=0)&(iy<len(Y))
        flat=iy[ok]*len(X)+ix[ok]
        z=data[ok]
        shape=len(Y),len(X)
        H=np.stack([np.bincount(flat,weights=v,minlength=np.prod(shape)).reshape(shape) for v in z.T])
        np.savez_compressed(out/(tag+'.npz'),fields=fields,X=X,Y=Y,xs=xs,ys=ys,z=H,total=data.sum(0))
        print(tag,ok.sum(),(raw['matched_loss2'][ok]).mean(),flush=True)
if __name__=='__main__':create()
