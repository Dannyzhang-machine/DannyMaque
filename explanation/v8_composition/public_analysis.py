"""Can a fixed program's public observations identify the opponent assignment law?
Use locked 600/600 seed split and no policy IDs in the classifier.
"""
from validation_load import archive
from validation_layout import TIME,LABELS
from common8 import stats, tofile, REPORT
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

# q0 is coded one. Z reweights games already sampled under H and D.
H=np.repeat([.25,0,0],[4,4,3])
D=np.repeat([0,.25,0],[4,4,3])
R=np.repeat([0,0,1/3],[4,4,3])
LAWS={'HD':(H,D),'ZR':((H+2*D)/3,R)}
RIDGE=.005

def features(a,limited=False):
    # Input is (..., opponent slot, public counter). Omit absolute placement,
    # metadata and the identity and behavior of the focal player.
    assert a.shape[-2:]==(3,len(LABELS))
    a=a.astype(float)
    n=a[...,[0]]
    assert np.all(n>0)
    if limited:
        b=a[...,[7,8,9,10,11,12,14]]/n
    else:
        b=np.concatenate([a[...,1:]/n,a[...,[2]]/np.maximum(1,a[...,[1]]),
                 a[...,[4,5,6]]/np.maximum(1,a[...,[3]])],axis=-1)
    z=[f(b,axis=-2) for f in (np.mean,np.std,np.min,np.max)]
    if not limited:z.append(np.log1p(n[...,0,:]))
    return np.concatenate(z,axis=-1)

def fit(x,P,Q):
    n,c,r,d=x.shape
    assert c==11 and r==4 and len(P)==len(Q)==11
    mass=np.broadcast_to(((P+Q)*.5)[None,:,None],(n,c,r)).ravel()/(n*r)
    pos=np.broadcast_to((P*.5)[None,:,None],(n,c,r)).ravel()/(n*r)
    assert abs(mass.sum()-1)<1e-10 and abs(pos.sum()-.5)<1e-10
    a=x.reshape(-1,d)
    center=mass@a
    scale=(mass@((a-center)**2)).clip(min=0)**.5
    scale=np.where(scale<1e-7,1.,scale)
    z=(a-center)/scale
    def objective(w):
        v=z@w[1:]+w[0]
        diff=mass*expit(v)-pos
        ll=mass@np.logaddexp(0.,v)-pos@v+RIDGE*(w[1:]@w[1:])
        grad=np.r_[diff.sum(),diff@z+2*RIDGE*w[1:]]
        return ll,grad
    sol=minimize(objective,np.zeros(d+1),method='L-BFGS-B',jac=True,
                 options={'gtol':1e-9,'ftol':1e-14,'maxiter':500})
    assert np.max(abs(sol.jac))<1e-6
    return dict(mu=center,scale=scale,coef=sol.x,train_penalized_loss=sol.fun,grad=np.max(abs(sol.jac)))

def test(x,fitted,P,Q):
    z=(x-fitted['mu'])/fitted['scale']
    s=z@fitted['coef'][1:]+fitted['coef'][0]
    # A tie gets half credit. Apply the weights within one matched set of walls.
    win=.5+.5*np.sign(s)
    tp=win.mean(2)@P
    tn=(1-win.mean(2))@Q
    accuracy=(tp+tn)/2
    gain=np.log(2.)-(np.logaddexp(0.,-s).mean(2)@P+np.logaddexp(0.,s).mean(2)@Q)/2
    assert np.all((accuracy>=-1e-10)&(accuracy<=1+1e-10))
    return np.stack([accuracy,gain,tp,tn],1)

def intervals(v):
    st=np.arange(len(v))//25
    assert len(v)%25==0
    blocks=v.reshape(-1,25,*v.shape[1:]).mean(1)
    return dict(wall=stats(v,st),groups25=stats(blocks,np.zeros(len(blocks),int)))

def compute(a,keep_models=True):
    assert a.shape==(1200,11,4,4,3,len(LABELS))
    out={}
    scores={}
    for slim in [False,True]:
        for law,(p,q) in LAWS.items():
            key=law+('_call_reach' if slim else '')
            out[key]={}
            z={}
            for j,t in enumerate(['1','4','8','end']):
                f=features(a[:,:,:,j],slim)
                np.testing.assert_allclose(features(a[:10,:,:,j,::-1,:],slim),f[:10],atol=1e-10)
                trained=fit(f[:600],p,q)
                v=test(f[600:],trained,p,q)
                t0=intervals(v)
                z[t]=v
                t0['TV_witness']=2*t0['wall']['mean'][0]-1
                t0['heldout_300s']=[v[:300].mean(0),v[300:].mean(0)]
                if keep_models:t0['model']=trained
                out[key][t]=t0
                scores[key+'_'+t]=v
            out[key]['end_minus_1']=intervals(z['end']-z['1'])
    return dict(n_train=600,n_test=600,fields=['accuracy','log_loss_improvement_nats','TPR','TNR'],
                l2=RIDGE,output=out),scores

def main():
    vals,byseed=compute(archive('obs'))
    for k,d in vals['output'].items():
        print(k,[(t,round(d[t]['wall']['mean'][0],5),round(d[t]['wall']['se'][0],5)) for t in ['1','4','8','end']])
    tofile('public_results.json',vals)
    np.savez_compressed(REPORT/'public_test_scores.npz',**byseed)
if __name__=='__main__':main()
