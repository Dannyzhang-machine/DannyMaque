"""Sensitivity to treating whole CUDA calls as dependent clusters.
Same mean contrasts. Confidence limits here are supplementary.
"""
from common8 import *
from oracle8 import oracle
import sys

def grouped(a,mode):
    if mode==25:
        return a.reshape(-1,25,*a.shape[1:]).mean(1),STRATA[::25]
    if mode==150:
        return a.reshape(-1,150,*a.shape[1:]).mean(1),SLOT[::150]
    if mode==300:
        order=np.array(more.pairs())
        q=a.reshape(32,150,*a.shape[1:])[order].mean((1,2))
        return q,SLOT[::150][order[:,0]]
    raise ValueError(mode)
def contrast(x,s,mode):
    z,st=grouped(x,mode)
    np.testing.assert_allclose(z.mean(0),x.mean(0),atol=1e-10)
    res=oracle(z,st)
    np.testing.assert_allclose(res['plugin'],s['plugin'],atol=1e-11)
    return dict(n_clusters=len(z),n_strata=len(np.unique(st)),point=res['plugin'],upper=res['upper_t'])
def run(full):
    a=measures(*load())['rank']
    ref=readjson(REPORT/'main_results.json')['decisions']
    h,d=a[:,:,:4],a[:,:,4:]
    hd=np.stack([h.mean(2),d.mean(2)],2)
    out={}
    for k in [25,150,300]:
        x,g=grouped(a,k)
        gains={}
        for key,(i,j) in TARGETS.items():
            u=x[:,j]-x[:,i]
            dm=u[:,4:].mean(1)
            dh=u[:,:4].mean(1)
            gains[key]=stats(np.stack([dm,dm-dh],1),g,alpha=.05/4)
        out[str(k)]={'D':contrast(d,ref['mix']['value'],k),
                 'H':contrast(h,ref['hom']['value'],k),
                 'HD':contrast(hd,ref['law_value']['J'],k),'cohort_gains':gains}
    if full:
        b=measures(*load('repeat'))['rank']
        r=readjson(REPORT/'repeat_results.json')['rank']['ZR']['J']
        zr=np.stack([(h.mean(2)+2*d.mean(2))/3,b.mean(2)],2)
        out['300']['ZR']=contrast(zr,r,300)
    print('Cluster stress tests',[(k,d['D']['upper']) for k,d in out.items()])
    tofile('clusters_all.json' if full else 'clusters_main.json',out)
if __name__=='__main__':run('--repeat' in sys.argv)
