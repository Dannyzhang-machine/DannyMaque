"""Audit each fresh validation with an independent calculation of key statistics."""
from common8 import *
from validation_load import archive
from scipy.special import expit
import sys

def independent_features(x,limited):
    # Work a column at a time to avoid sharing any classifier feature code.
    x=x.astype(float)
    n=x[...,0]
    def divide(i,j):return x[...,i]/np.maximum(1.,x[...,j])
    if limited:
        v=[divide(j,0) for j in (7,8,9,10,11,12,14)]
    else:
        v=[divide(j,0) for j in range(1,16)]+[divide(2,1)]+[divide(i,3) for i in [4,5,6]]
    groups=[[np.mean(q,axis=3) for q in v],[np.sqrt(np.mean((q-q.mean(3,keepdims=True))**2,axis=3)) for q in v],
            [np.min(q,axis=3) for q in v],[np.max(q,axis=3) for q in v]]
    z=sum(groups,[])
    if not limited:z.append(np.log(1+n[:,:,:,0]))
    return np.stack(z,-1)

def public():
    x=archive('obs')
    m=readjson(REPORT/'public_results.json')
    assert m['n_train']==m['n_test']==600
    checks={}
    with np.load(REPORT/'public_test_scores.npz') as scores:
        for k,v in m['output'].items():
            mixed=k.startswith('ZR')
            limited=k.endswith('reach')
            checks[k]={}
            for i,t in enumerate(['1','4','8','end']):
                # Explicit direct averaging of the three groups, independent of fitted weights.
                def pair(u):
                    h=u[:,:4].mean((1,2)); d=u[:,4:8].mean((1,2)); r=u[:,8:].mean((1,2))
                    return ((h+2*d)/3,r) if mixed else (h,d)
                model=v[t]['model']
                x0=independent_features(x[:,:,:,i],limited)
                tr=x0[:600]
                center=np.mean(np.stack(pair(tr)),axis=(0,1))
                scale=np.sqrt(np.mean(np.stack(pair((tr-center)**2)),axis=(0,1)))
                np.testing.assert_allclose(center,model['mu'],atol=1e-9)
                np.testing.assert_allclose(np.where(scale<1.e-7,1.,scale),model['scale'],atol=1e-9)
                z=(x0-np.array(model['mu']))/np.array(model['scale'])
                w=np.array(model['coef'])
                logits=np.einsum('abck,k->abc',z,w[1:])+w[0]
                prob=expit(logits[:600])
                inputs=np.concatenate([np.ones(z[:600].shape[:-1]+(1,)),z[:600]],-1)
                grad=(pair(inputs*(prob[...,None]-1))[0]+pair(inputs*prob[...,None])[1]).mean(0)/2
                grad[1:]+=.01*w[1:]
                assert abs(grad).max()<1.1e-6
                test=logits[600:]
                P,Q=pair(np.where(test>0,1.,np.where(test<0,0.,.5)))
                gain=np.log(2)+(pair(np.log(expit(test)))[0]+pair(np.log(expit(-test)))[1])/2
                out=np.stack([(P+1-Q)/2,gain,P,1-Q],axis=1)
                saved=scores[k+'_'+t]
                np.testing.assert_allclose(out,saved,atol=1.e-8)
                np.testing.assert_allclose(out.mean(0),v[t]['wall']['mean'],atol=1e-9)
                check=out.reshape(24,25,4)
                np.testing.assert_allclose(check.mean(1).std(0,ddof=1)/np.sqrt(24),v[t]['groups25']['se'],atol=1e-10)
                np.testing.assert_allclose(np.sqrt(check.var(1,ddof=1).mean(0)/600.),v[t]['wall']['se'],atol=1e-10)
                checks[k][t]=dict(accuracy=out[:,0].mean(),max_gradient=np.max(abs(grad)))
    tofile('public_verified.json',checks)
    print('Verified public features, ridge criterion, confusion probabilities, cross-entropy and SEs')

def external():
    x=archive('extra')
    m=readjson(REPORT/'external_results.json')['wall']
    proxy=readjson(REPORT/'main_results.json')['panel']['seat_mean']['mean']
    order=sorted(range(4),key=lambda i:-sum(proxy[i][4:]))
    assert m['order']==order
    # Independent credit by number of opponents beaten by the focal seat.
    u=np.zeros((3600,16))
    for j in range(4):
        y=x[:,:,j,j]
        for k in range(4):
            if k==j:continue
            w=x[:,:,j,k]
            u+=np.where((y>w)|((y==w)&(j<k)),.125,-.125)
    y=u.reshape(3600,4,4)
    np.testing.assert_allclose(y.mean(0),m['per_table']['mean'])
    p=y.mean(2)
    # For four candidates the higher-vs-lower advantage is a linear contrast
    # with coefficients 3, 1, -1, -3 in the fixed transfer order.
    values=p[:,order]@np.array([3.,1.,-1.,-3.])/6
    est=values.mean()
    var=values.reshape(-1,6,25).transpose(1,0,2).reshape(6,-1).var(1,ddof=1).mean()/len(values)
    np.testing.assert_allclose([est,np.sqrt(var)],[m['rank_advantage']['mean'],m['rank_advantage']['se']])
    phi=y.mean(0)
    baseline=phi.mean(1).max()
    oracle=phi.max(0).mean()-baseline
    regret=baseline-phi[order[0]].mean()
    np.testing.assert_allclose([oracle,regret],[m['local']['plugin'],m['fixed_cost']['point']],atol=1e-10)
    tofile('external_verified.json',dict(order=order,oriented=est,se=np.sqrt(var),V=oracle,fixed_loss=regret))
    print('Verified transfer order, pair advantage, rank, V and fixed regret')
if __name__=='__main__':
    if sys.argv[1]=='obs':public()
    elif sys.argv[1]=='extra':external()
    else:raise ValueError('obs or extra')
