"""Empirical attack/safety comparison. All counterfactual labels are immediate.
Use one pool including no danger, not only cases defined by concealed hands.
Budgets calibrated solely from the offensive values within each public stratum.
"""
from hand_paths import *
from types import SimpleNamespace
d=SimpleNamespace(**np.load(A/'decisions.npz'))
pid=(d.game.astype('i8')*100000+d.hand)*4+d.actor
ix=np.flatnonzero(d.threats)
ix=ix[np.unique(pid[ix],return_index=True)[1]]
first=np.zeros(len(pid),bool);first[ix]=1
def cache():
    blocks=[]
    for u in load(O/'config.json')['source_ids']:
        with np.load(O/'raw'/('%05d.npz'%u)) as f:
            n=len(f['legal'])
            blocks.append((f['id'][:,1],f['legal'],f['attack'],f['win'],f['risk'],f['choice'],
                     (f['pay']>0).any(1),f['riichi'],f['safe'],f['L0_ron'],f['L0_bag_ron'],f['L1_ron']))
    return (np.concatenate(x) for x in zip(*blocks))
event,legal,atk,win,risk,choice,hit,ri,safe,p0,pb,p1=cache()
assert np.array_equal(event,d.event)
row=np.arange(len(event))
# Look at top two offensive candidates. Only for the diagnostic, restrict
# to pairs where exactly one tile can lose immediately, with the opponent
# identified by the actual tenpai label. Compare probabilities only.
order=np.lexsort((-win.astype(float),-np.where(legal,atk,-np.inf)),axis=1)[:,:2]
u,v=order.T
assert np.array_equal(hit[row,u],d.price>0)
one=hit[row,u]^hit[row,v]
s=np.where(hit[row,u],v,u)
y=np.where(hit[row,u],u,v)
p=np.stack([p[row,d.opp,y]-p[row,d.opp,s] for p in (p0,pb,p1)],1)
wins=(p>0)+.5*(p==0)
known=safe[row,d.opp,np.r_[np.arange(34),4,13,22][s]]
rng=np.random.default_rng(20261222)
w=np.zeros((2000,1030))
for sel in (True,False):
    ii=np.unique(d.game[d.selected==sel])
    w[:,ii]=rng.multinomial(len(ii),np.full(len(ii),1/len(ii)),size=len(w))
def summary(label,ii,values):
    games=d.game[ii]
    a=np.stack([np.bincount(games,weights=col,minlength=1030) for col in values.T],1)
    z=(w@a)/(w@np.bincount(games,minlength=1030))[:,None]
    print(label,len(games),values.mean(0).round(6),'increments CI',np.quantile(np.diff(z,axis=1),[.025,.975],axis=0).T.round(6).tolist())
for label,cond in [('hidden',d.ri==0),('riichi',d.ri>0)]:
    for sub,flag in [('all',True),('notown',~known),('first',first)]:
        ii=np.flatnonzero(cond&one&(d.ready==1)&flag)
        summary('pair '+label+sub,ii,wins[ii])
# Compare linear attack-risk rules at common mean offensive cost. Choose gamma
# by binary search within each public stratum, without consulting ron labels.
# Use all decisions, including false alarms. Keep tie rule identical.
for label,cond in [('riichi',d.ri>0),('quiet',d.ri==0)]:
    ix=np.flatnonzero(cond&~d.fallback)
    i=np.arange(len(ix))
    ev=np.where(legal[ix],atk[ix],-np.inf).astype(float)
    maxa=ev.max(1)
    aw=win[ix]
    # discard dominated candidates to accelerate the sweep
    def rule(k):
        r=risk[ix,k].astype(float)
        def evaluate(gamma):
            z=ev-gamma*r
            ch=np.where(z==z.max(1,keepdims=True),aw,-np.inf).argmax(1)
            return ch,(maxa-ev[i,ch]).mean()
        orig,cost=evaluate(1)
        assert np.all(orig==choice[ix,k])
        return evaluate,cost
    rules=[rule(k) for k in range(3)]
    for target in [x[1] for x in rules]:
        results=[];coefs=[];actual=[]
        for f,cost in rules:
            lo,hi=0,5
            for _ in range(22):
                gamma=(lo+hi)/2
                ch,raw=f(gamma)
                if raw>target:hi=gamma
                else:lo=gamma
            assert abs(raw-target)<0.08,(raw,target)
            results.append(ch);coefs.append(round(gamma,4));actual.append(round(raw,3))
        print(label,'weight',coefs,'sacrificed',actual,flush=True)
        picks=np.stack(results,1)
        for typ,m in [('all',np.ones(len(ix),bool)),('first',first[ix]&(d.ready[ix]==1))]:
            ids=ix[m]
            summary(typ+' hit',ids,hit[ids[:,None],picks[m]].astype(float))
            print(typ+' sacrifice',(maxa[m,None]-ev[i[m,None],picks[m]]).mean(0).round(4))
