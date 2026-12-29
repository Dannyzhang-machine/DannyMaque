"""Locked transfer test of a single ranking against four new opponents."""
from common8 import *
from validation_load import archive
from validation_layout import NEW_POL, NEW_OPP
from oracle8 import oracle
from scipy.stats import t as student

def fresh_values(scores):
    assert scores.shape==(3600,16,4,4) and (scores.sum(-1)==1000).all()
    x=scores.astype('i4')
    rk=ranks(x)
    np.testing.assert_array_equal(rk,np.argsort(np.argsort(-x,kind='stable',axis=-1),axis=-1))
    own=np.diagonal(rk,axis1=-2,axis2=-1)
    return (1.5-own.mean(-1)).reshape(3600,4,4)

def two_samples(new,old,snew,sold,alpha=.05/4):
    assert new.ndim==old.ndim==2
    mu=new.mean(0)-old.mean(0)
    var=[];dfs=[]
    for x,s in [(new,snew),(old,sold)]:
        for ids in groups_of(s):
            var.append(x[ids].var(0,ddof=1)*len(ids)/len(s)**2)
            dfs.append(len(ids)-1)
    v=np.stack(var)
    se=np.sqrt(v.sum(0))
    part=(v**2/np.array(dfs)[:,None]).sum(0)
    df=np.where(se>0,se**4/np.maximum(part,1e-95),np.inf)
    radius=student.isf(alpha/2,df)*se
    return dict(mean=mu,se=se,lo=mu-radius,hi=mu+radius,alpha=alpha)

def frozen_difference(new,old,st,sold):
    # Rank from old walls without ever inspecting the new payoff.
    s=old.mean((0,2))
    order=np.argsort(-s,kind='stable')
    base=order[0]
    better,worse=np.array(list(it.combinations(order,2))).T
    allpairs=new[:,better,:]-new[:,worse,:]
    wins=allpairs.mean((1,2))
    oldcost=new.mean(2)-new[:,base].mean(1,keepdims=True)
    lo=stats(oldcost,st,alpha=.1/(len(s)-1))['lo']
    up=stats(oldcost,st,alpha=.1)['hi']
    oldgap=np.stack([old[:,j]-old[:,i] for i,j in TARGETS.values()],1).mean(2)
    g=np.stack([new[:,j]-new[:,i] for i,j in TARGETS.values()],1)
    targets=g.mean(2)
    top=new.mean((0,2))
    # Equivalent utility from expected gains for a uniformly drawn two-option menu.
    regret=(np.abs(allpairs.mean((0,2))).mean()-wins.mean())/2
    assert regret>=-1e-12
    return dict(order=order,old_fixed=s,new_fixed=top,
                index_pairs=np.stack([better,worse],1),oriented=stats(allpairs.mean(2),st),
                rank_advantage=stats(wins,st),fixed_cost=dict(point=oldcost.mean(0).max(),upper=up.max(),lower=lo.max()),
                avg_pair_estimated_cost=regret,per_table=stats(new,st),
                gains_intervals=stats(targets,st,alpha=.05/4),
                change_intervals=two_samples(targets,oldgap,st,sold),
                ordinary=stats(targets,st),adversary_present=stats(g[:,:,1:].mean(2)-g[:,:,0],st,alpha=.05/2),
                local=oracle(new,st,labels=NEW_POL,finite=True),
                cost_to_frozen=oracle(new,st,labels=NEW_POL,reference=base,finite=True))
def calculate(y,x):
    st=(np.arange(3600)//25)%6
    assert tuple(POL[:4])==NEW_POL
    assert x.shape==(4800,4,4)
    out=frozen_difference(y,x,st,STRATA)
    batch_y=y.reshape(-1,25,4,4).mean(1)
    batch_x=x.reshape(-1,25,4,4).mean(1)
    other=frozen_difference(batch_y,batch_x,st[::25],STRATA[::25])
    for label in ['rank_advantage','gains_intervals','change_intervals']:
        np.testing.assert_allclose(out[label]['mean'],other[label]['mean'],atol=1e-10)
    return dict(policies=NEW_POL,opponents=NEW_OPP,trios=list(it.combinations(NEW_OPP,3)),wall=out,block25=other)
def run():
    raw=archive('extra')
    new=fresh_values(raw)
    old=measures(*load('main'))['rank'][:,:4,4:]
    out=calculate(new,old)
    # Cross-check the four-program candidate set on the original table.
    cmp=oracle(old,STRATA)
    order=readjson(REPORT/'ordering_main.json')
    past=next(r for r in order['menus']['D']['per_size']['4']['subsets'] if r['group']==list(range(4)))
    np.testing.assert_allclose([past['plugin'],past['upper']],[cmp['plugin'],cmp['upper_t']])
    out['old_V']=cmp
    tofile('external_results.json',out)
    for key in ['order','rank_advantage','fixed_cost','gains_intervals','change_intervals','local']:
        print(key,out['wall'][key])
if __name__=='__main__':run()
