"""Check the two-plus-one extension algebra and run it on synthetic scores."""
import test8
from analyze_repeat import *
from diagnostics8 import best_defect
def synthetic():
    H,D,R,Z,I=law_rows()
    zero,first,second,third=features()
    np.testing.assert_allclose(Hproj(first[:4].T),first[4:8].T)
    np.testing.assert_allclose(predict_two(second.T),second[4:8].T,atol=1.e-14)
    np.testing.assert_allclose(R@second,Z@second,atol=1.e-14)
    assert np.max(abs(R@third-Z@third))>0.1
    aa,bb=test8.panel()
    cc,dd=test8.panel('repeat')
    m=measures(aa,bb)['rank']
    r=measures(cc,dd)['rank']
    y=stack_data(m,r)
    z=compare_laws(m,r,True)
    assert len(holdout(y))==2
    assert 'D_from_HR' in contrast_norms(y)
    print(full_lp(y)['two']['maximum'])
    # Adding the same opponent-only function cannot affect centered projections.
    orig=projected(y,I)
    after=projected(y+np.linspace(0.,1.,20)[None,None,:],I)
    for k,v in orig['parts'].items():
        for key in v:
            np.testing.assert_allclose(v[key],after['parts'][k][key],atol=1.e-12)
    rng=np.random.default_rng(2908)
    test=rng.uniform(size=(6,10))@second.T
    q=projected(np.broadcast_to(test,(4800,6,20)),I)
    assert q['parts']['degree3']['raw_sq']<1e-20
    # Projection residual invariance up to a constant.
    assert best_defect(test[0],second)<1.e-10
    print('repeat tests passed')
if __name__=='__main__':synthetic()
