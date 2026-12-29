"""Off-line identity, arithmetic and split checks, with no access to real outcomes."""
from validation_layout import *
from public_analysis import features, fit, test, LAWS,compute
from external_analysis import calculate,fresh_values
import tempfile

def score_check(rng):
    x=rng.integers(50,400,(3600,16,4,4),dtype=np.int16)
    x[:,:,:,3]=1000-x[:,:,:,:3].sum(-1)
    v=fresh_values(x)
    scores=np.zeros_like(v.reshape(3600,16))
    for j in range(4):
        for k in range(4):
            if k==j:continue
            a=x[:,:,j,j]
            b=x[:,:,j,k]
            scores+=np.where((a>b)|((a==b)&(j<k)),.125,-.125)
    np.testing.assert_array_equal(v.reshape(3600,16),scores)
    old=rng.uniform(-.15,.15,(4800,4,4))
    q=calculate(v,old)
    tr=q['wall']
    direct=np.mean([v[:,i]-v[:,j] for i,j in it.combinations(tr['order'],2)])
    np.testing.assert_allclose(direct,tr['rank_advantage']['mean'])
    assert tr['rank_advantage']['se']>0
    target=np.stack([v[:,2]-v[:,1],v[:,3]-v[:,0]],axis=1).mean((0,2))
    np.testing.assert_allclose(target,tr['gains_intervals']['mean'])
    print('new opponent menu algebra OK')

def public_check(rng):
    counts=np.ones((1200,11,4,4,3,len(LABELS)),np.int16)
    counts[...,1:]=rng.integers(1,5,size=counts[...,1:].shape)
    counts[...,0]=np.array([1,4,8,12])[None,None,None,:,None]
    counts[:,:4,:,:,1,10]+=20
    x,test_rows=compute(counts)
    assert x['output']['HD']['end']['wall']['mean'][0]>.995
    assert x['output']['HD_call_reach']['end']['wall']['mean'][0]>.995
    v=np.ones((20,11,4,3,len(LABELS)))
    p,q=LAWS['HD']
    m=features(v)
    model=fit(m,p,q)
    acc=test(m,model,p,q)
    np.testing.assert_allclose(acc[:,0],.5,atol=1e-11)
    np.testing.assert_allclose(acc[:,1],0.,atol=1e-11)
    with tempfile.TemporaryDirectory() as tmp:
        import common8, verify_validation as independent
        root=Path(tmp)
        original=common8.REPORT
        try:
            common8.REPORT=independent.REPORT=root
            common8.tofile('public_results.json',x)
            np.savez_compressed(root/'public_test_scores.npz',**test_rows)
            independent.archive=lambda _:counts
            independent.public()
        finally:
            common8.REPORT=independent.REPORT=original
        # An explicit wire-format check: arbitrary hidden metadata changes never affect a count.
        rows=[dict(type='start_game',names=['a','b','c','d'])]
        for i in range(10):
            rows.extend([dict(type='start_kyoku',tehais=['unobserved']),dict(type='dahai',actor=0,pai='E',tsumogiri=False),
                   dict(type='pon',actor=1),dict(type='reach',actor=2),dict(type='dahai',actor=2,pai='1m',tsumogiri=True),
                   dict(type='hora',actor=3,deltas=[1,2,3,4]),dict(type='end_kyoku')])
        def convert():
            f=Path(tmp)/'example.json.gz'
            with gzip.open(f,'wt') as z:
                for r in rows:z.write(json.dumps(r)+'\n')
            return summarize(f,0)
        a=convert()
        for r in rows:
            r.update(names=['different'],tehais=['private'],deltas=[-1],hidden='junk')
        b=convert()
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(b[:,0,8],[1,4,8,10])
        np.testing.assert_array_equal(b[:,1,11],[1,4,8,10])
        assert not b[:,2,1:].any()
    print('features, rotation, hidden data and balanced-mass checks OK')

if __name__=='__main__':
    test_layout()
    rng=np.random.default_rng(312417)
    score_check(rng)
    public_check(rng)
