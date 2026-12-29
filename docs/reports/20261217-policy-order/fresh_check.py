"""Analyze only the pre-specified, fresh 600-wall ranking check after all blocks finish."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
from run_order import N, BATCH, SEED, KEY, TRIOS, PAIR, task

here=Path(__file__).resolve().parent
def get_data():
    with np.load(here/'fresh.npz',allow_pickle=False) as f:
        assert N==24 and BATCH==25
        assert f['names'].tolist()==[task(k) for k in range(N)]
        np.testing.assert_array_equal(f['seed'], SEED+BATCH*np.arange(N))
        np.testing.assert_array_equal(f['key'], np.repeat(KEY,N))
        np.testing.assert_array_equal(f['gpu'],np.arange(N)%2)
        r,s=f['ranks'],f['scores']
    assert r.shape==s.shape==(24,4,25,4,4)
    assert (s.sum(axis=-1)==100000).all()
    np.testing.assert_array_equal(np.argsort(np.argsort(-s,axis=-1,kind='stable'),axis=-1),r)
    # Each focal player starts at position 0, rotating 0,1,2,3 on that wall.
    # For each of the four conditions, check tracking using the stored labels.
    for k in range(N):
        for row in task(k):
            for i in range(4):
                assert (row[-i:]+row[:-i])[i]==row[0]
    x=1+np.diagonal(r,axis1=-2,axis2=-1).mean(axis=-1)
    assert x.shape==(24,4,25)
    # Device x permutation, each stratum two 25-wall blocks.
    rows=x.transpose(0,2,1).reshape(6,2,2,25,4)
    return rows.transpose(0,2,1,3,4).reshape(12,50,2,2)
def stat(x):
    # Neyman variance of the equally weighted stratum means, approximate
    # t limits with Satterthwaite degrees of freedom.
    strata,n=x.shape
    mu=x.mean()
    terms=x.var(1,ddof=1)/n/(strata**2)
    se=np.sqrt(terms.sum())
    df=terms.sum()**2/np.sum(terms**2/(n-1))
    r=t.ppf(.975,df)*se
    return dict(gain=mu,se=se,df=df,ci95=[mu-r,mu+r],
                p_gt0=t.sf(mu/se,df),p_lt0=t.cdf(mu/se,df))
def main():
    X=get_data()
    gains=X[:,:,:,1]-X[:,:,:,0]
    table1,table2=gains[:,:,0],gains[:,:,1]
    d=table1-table2
    out=dict(pair=PAIR,trios=TRIOS,seeds=600,games=int(X.size*4),
             mean_ranks=X.mean((0,1)).tolist(),first=stat(table1),second=stat(table2),
             interaction=stat(d),overall=stat((table1+table2)/2),
             per_order=gains.reshape(6,2,50,2).mean((1,2)).tolist(),
             per_gpu=gains.reshape(6,2,50,2).mean((0,2)).tolist())
    out['reversal_p']=max(out['first']['p_gt0'],out['second']['p_lt0'])
    # Paired bootstrap within the same 12 strata for robustness.
    rng=np.random.default_rng(20261217)
    draws=np.zeros((10000,2))
    for z in gains:
        draws+=rng.multinomial(50,np.full(50,.02),size=10000)@z/600
    draws=np.c_[draws,draws[:,0]-draws[:,1]]
    out['bootstrap_ci95_first_second_interaction']=np.quantile(draws,[.025,.975],axis=0).T.tolist()
    (here/'fresh.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(out,indent=1))
if __name__=='__main__':
    main()
