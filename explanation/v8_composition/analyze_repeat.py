"""All 20 compositions. Test whether higher-order effects change the value of switching.
The 25-wall block is the variance stratum when a rotated R subsample is used.
"""
import csv
from itertools import combinations, product
from common8 import *
from diagnostics8 import qstat, gap, Hproj, best_defect
from oracle8 import binary

def features(lineups=ALLT):
    # The span of functions of at most 1 or 2 opponents after averaging seat order.
    single=np.array([np.bincount(t,minlength=4) for t in lineups],float)/3
    labels=[(i,k) for i in range(4) for k in range(i,4)]
    second=np.zeros((len(lineups),len(labels)))
    for n,t in enumerate(lineups):
        for a,b in combinations(t,2):
            second[n,labels.index(tuple(sorted((a,b))))]+=1/3
    return np.ones((len(lineups),1)),single,second,np.eye(len(lineups))

def law_rows():
    H=np.r_[np.full(4,.25),np.zeros(16)]
    D=np.r_[np.zeros(4),np.full(4,.25),np.zeros(12)]
    R=np.r_[np.zeros(8),np.full(12,1/12)]
    Z=(H+2*D)/3.
    I=H/16+3*D/8+9*R/16
    _,x,w,_=features()
    np.testing.assert_allclose(H@x,D@x)
    np.testing.assert_allclose(H@x,R@x)
    np.testing.assert_allclose(Z@w,R@w)
    vals,ct=np.unique(np.sort(np.array(list(product(range(4),repeat=3))),axis=1),axis=0,return_counts=True)
    p={tuple(y):k/64 for y,k in zip(vals,ct)}
    np.testing.assert_allclose(I,[p[tuple(sorted(t))] for t in ALLT])
    return H,D,R,Z,I

def aggregate(m,r):
    h=m[:,:,:4].mean(2); d=m[:,:,4:].mean(2); a=r.mean(2)
    z=(h+2*d)/3
    l2=(h+a)*.5-d
    l3=z-a
    np.testing.assert_allclose(1.5*l2+.75*l3,h-d,atol=1.e-9)
    return dict(H=h,D=d,R=a,Z=z,L2=l2,L3=l3)
def projected(a,weights):
    """Expected squared norm over lineups of the row-centered payoffs.
    Equals one half the average squared replacement gain with iid candidate draws.
    """
    x=a-a.mean(1,keepdims=True)
    previous=0
    out={}
    z=x*np.sqrt(weights)[None,None,:]
    Q=[]
    fold=(np.arange(N)%25)<12
    for j,F in enumerate(features()):
        B=np.sqrt(weights)[:,None]*F
        u,s,_=np.linalg.svd(B,full_matrices=False)
        P=u[:,s>1.e-9]@u[:,s>1.e-9].T
        assert (s>1.e-9).sum()==[1,4,10,20][j]
        proj=P-previous
        np.testing.assert_allclose(proj@proj,proj,atol=1.e-11)
        previous=P
        zz=(z@proj)*np.sqrt(20)
        Q.append(zz)
        # Faster norm computation without building covariance of all 120 variables.
        out['degree'+str(j)]=qfast(zz,fold)
    np.testing.assert_allclose(sum(Q),z*np.sqrt(20),atol=1.e-8)
    tot=qfast(z*np.sqrt(20),fold)
    for attr in ['raw_sq','sampling_sq','corrected_sq','half_product']:
        np.testing.assert_allclose(sum(v[attr] for v in out.values()),tot[attr],atol=1.e-8,rtol=1.e-9)
    return dict(parts=out,total=tot)

def qfast(x,mask):
    avg=x.mean(0)
    raw=(avg**2).mean()
    # Blocks of 25 are in wall order.
    within=x.reshape(len(x)//25,25,-1).var(1,ddof=1).mean()/len(x)
    cp=(x[mask].mean(0)*x[~mask].mean(0)).mean()
    eff=raw-within
    return dict(raw_sq=raw,sampling_sq=within,corrected_sq=eff,positive_root=np.sqrt(max(0,eff)),half_product=cp)
def compare_laws(m,r,finite=False):
    agg=aggregate(m,r)
    h,d,rep,z=[agg[key] for key in ['H','D','R','Z']]
    full=stack_data(m,r)
    H,D,R,Z,W=law_rows()
    for a,p in zip([h,d,rep,z],[H,D,R,Z]):
        np.testing.assert_allclose(a,full@p,atol=1.e-9)
    out=dict(ZR=binary(z,rep,BLOCK,finite=finite),L2_info=binary((h+rep)/2,d,BLOCK,finite=finite),
             law_means=stats(np.stack([h,rep,d],2),BLOCK))
    for name,(i,j) in TARGETS.items():
        vals={k:v[:,j]-v[:,i] for k,v in agg.items()}
        out[name]=dict(averages={k:stats(v,BLOCK) for k,v in vals.items()},
            sim4=stats(np.column_stack([vals['L2'],vals['L3']]),BLOCK,alpha=.05/4))
    out['projections']={label:projected(full,p) for label,p in [('iid',W),('equal',np.full(20,.05))]}
    return out

def predict_two(y):
    """Canonical interpolation from the homogeneous and two-type columns.
    Exact for any payoff with pair interactions and seat permutation symmetry."""
    terms=[]
    for q in TH:
        idx=[j+8 for j,r in enumerate(RTAB) if set(r).issubset(set(q))]
        assert len(idx)==6
        terms.append(y[...,idx].sum(-1)/4-y[...,list(q)].sum(-1)/6)
    return np.stack(terms,axis=-1)

def holdout(a):
    # Fit from hom and/or R cells and test distinct D with disjoint wall seeds.
    folds=(np.arange(N)%25)<12
    out=[]
    for pick in [folds,~folds]:
        xtrain=a[pick].mean(0)
        ht=xtrain[:,:4]
        test=a[~pick,:,4:8]
        p0=np.broadcast_to(ht.mean(1,keepdims=True),(6,4))
        p1=Hproj(ht)
        p2=predict_two(xtrain)
        split={}
        for l,p in [('constant_gain',p0),('composition',p1),('second_order',p2)]:
            d=gap(test-p)
            delta=(gap(test-p0)**2-d*d).mean((1,2))
            split[l]=dict(matches_per_policy_per_D=4*len(test),rmse=np.sqrt(np.mean(d.mean(0)**2)),
                      mse_improvement=stats(delta,BLOCK[~pick]),
                      recommended=p.argmax(0),fixed=int(ht.mean(1).argmax()),
                      selection=stats((test[:,p.argmax(0),np.arange(4)]-test[:,ht.mean(1).argmax(),:]).mean(1),
                                      BLOCK[~pick]))
        out.append(split)
    return out

def contrast_norms(a):
    x=gap(a)
    e1=x[:,:,4:8]-Hproj(x[:,:,:4])
    e2=x[:,:,4:8]-predict_two(x)
    h=x[:,:,:4]
    hetero=h-h.mean(2,keepdims=True)
    coeff=(np.arange(N)%25)<12
    err=np.stack([x[:,:,8+i]-h[:,:,x0]*2/3-h[:,:,x2]/3 for i,(x0,_,x2) in enumerate(RTAB)],-1)
    skew=np.stack([x[:,:,8+RTAB.index((i,i,j))]-x[:,:,8+RTAB.index((j,j,i))]
                  -(h[:,:,i]-h[:,:,j])/3 for i,j in combinations(range(4),2)],-1)
    return {k:qfast(v,coeff) for k,v in [('Hvariation',hetero),('R_from_H',err),
             ('D_from_H',e1),('D_from_HR',e2),('Rasymmetry',skew)]}

def full_lp(a):
    """Worst observed change at fixed first or second marginals.
    The supremum computed on data is deliberately labeled descriptive."""
    x=gap(a).mean(0)
    _,singles,pairs,_=features()
    ans={}
    for label,X in [('single',singles),('two',pairs)]:
        v=np.array([2*best_defect(row,X) for row in x])
        ans[label]=dict(per_pair=v,maximum=v.max(),policy_pair=PAIRS[v.argmax()])
    assert np.all(ans['single']['per_pair']+1.e-9>=ans['two']['per_pair'])
    return ans
def run():
    s1,r1=load('main')
    s2,r2=load('repeat')
    a=measures(s1,r1)
    b=measures(s2,r2)
    y=stack_data(a['rank'],b['rank'])
    z=dict(labels=CODES,policy=POL,mean_rank=2.5-y.mean(0),se=stats(y,BLOCK)['se'],
           extra_games=r2.size//4,full_lp_descriptive=full_lp(y),order_checks=contrast_norms(y),holdout=holdout(y))
    for k in ['rank','points','penalty','ladder']:
        z[k]=compare_laws(a[k],b[k],finite=(k=='rank'))
    tofile('repeat_results.json',z)
    with (REPORT/'complete_means.csv').open('w',encoding='utf-8',newline='') as fp:
        out=csv.writer(fp)
        out.writerow(['policy','other_three','mean_rank','standard_error','n_walls','games'])
        for i,p in enumerate(POL):
            for j,t in enumerate(CODES):
                n=N if j<8 else N//4
                out.writerow([p,t,z['mean_rank'][i,j],z['se'][i,j],n,n*4])
    print('Additional games',z['extra_games'],'J(Z,R)',z['rank']['ZR']['J'])
    print('composition components',z['rank']['projections']['iid'])
if __name__=='__main__':run()
