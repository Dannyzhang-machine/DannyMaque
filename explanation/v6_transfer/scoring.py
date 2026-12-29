"""Exploratory paired rescoring on existing, fixed-policy Strong-10 matches."""
from pathlib import Path
import json, numpy as np
from jobs import A,B,common
REPORT=Path(__file__).resolve().parents[2]/'docs/reports/20261214-transfer'
SEED=20261214

def ci(values):
    return np.quantile(values,[.025,.975],axis=0).tolist()

def value(raw):
    rank,score=raw[...,0],raw[...,1]
    rho=1.5-rank
    penalty=-180*(rank==3)
    points=-((25000-score)//1000)
    return np.stack([rho,70*rho+penalty,70*rho+penalty+30+points,rank==3,points],-1).mean(-2)

def selector(x):
    # x is policy A minus Saint-3. Same split for every opponent, both policies and rewards.
    rng=np.random.default_rng(SEED)
    n=len(x)
    rows=[]
    for _ in range(200):
        fold=x[rng.permutation(n)].reshape(5,n//5,*x.shape[1:]).mean(1)
        train=(fold.sum(0)-fold)/4
        specific=train>=0
        common_choice=train.mean(1,keepdims=True)>=0
        rows.append([((specific.astype(int)-common_choice)*fold).mean((0,1)),
                     (specific!=common_choice).mean((0,1)),
                     (specific*fold).mean((0,1)),(common_choice*fold).mean((0,1))])
    return np.mean(rows,0)

def analyze(path):
    opponents=[B]+[n for n in common if n!='saint3']
    with np.load(path/'prior.npz') as d:
        x=np.stack([value(d[f'{A}__{n}'])-value(d[f'saint3__{n}']) for n in opponents],axis=1)
    assert x.shape==(200,8,5)
    np.testing.assert_allclose(70*x[...,0]-180*x[...,3],x[...,1],atol=1e-10)
    np.testing.assert_allclose(x[...,1]+x[...,4],x[...,2],atol=1e-10)
    w=np.random.default_rng(SEED).multinomial(200,[1/200]*200,size=10000)/200
    boot=(w@x.reshape(200,-1)).reshape(-1,8,5)
    avg=x.mean(0)
    center=lambda v:v-v.mean(axis=-2,keepdims=True)
    s2=(center(avg)**2).mean(0)
    noise=(center(boot-avg)**2).mean((0,1))
    cv=selector(x[:,:,:3])
    # Fixed in advance: choose on first 100 and evaluate on final 100 without re-selection.
    train=x[:100,:,:3].mean(0)
    diff=(train>=0).astype(int)-(train.mean(0)>=0)
    net=(diff*x[100:,:,:3]).mean(1)
    test_w=np.random.default_rng(SEED+1).multinomial(100,[.01]*100,size=10000)/100
    out={'games':12800,'wall_clusters':200,'contrast':'it240 minus saint3, higher is better except P4',
        'opponents':opponents,'scores':['rank_advantage','placement_bonus','Saint3','P4','point_component'],
        'cell_means':avg.tolist(),'mean':avg.mean(0).tolist(),'ci':ci(boot.mean(1)),
        'RMS_across_trios':np.sqrt(s2).tolist(),'noise_RMS':np.sqrt(noise).tolist(),
        'corrected_RMS':np.sqrt(np.maximum(0,s2-noise)).tolist(),
        'cv_selectors':dict(zip(['separate_minus_shared','fraction_different','separate_over_saint3','shared_over_saint3'],cv.tolist())),
        'first_half_train':{'individual_it240':(train>=0).astype(int).tolist(),'shared_it240':(train.mean(0)>=0).astype(int).tolist(),
            'test_net':net.mean(0).tolist(),'conditional_ci':ci(test_w@net)}}
    (path/'scoring.json').write_text(json.dumps(out,indent=2)+'\n')
    return out

if __name__=='__main__': print(json.dumps(analyze(REPORT)))
