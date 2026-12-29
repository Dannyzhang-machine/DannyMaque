"""Whole-sample value of extra discard history. Run on the data host.
Compute a single matched average attack cost over all eligible decisions.
No concealed outcome is used to select the risk coefficient.
"""
from hand_paths import O, A, load, sha, np
from hand_decisions import best
def run():
    cfg=load(O/'config.json')
    checks=load(O/'sha256.json')
    assert cfg['gamma']==1
    d=np.load(A/'decisions.npz')
    keep=~d['fallback']
    g=d['game'][keep]
    blocks=[]
    for game,u in enumerate(cfg['source_ids']):
        file=O/'raw'/('%05d.npz'%u)
        assert sha(file)==checks[file.name]
        with np.load(file) as z:
            ok=~z['fallback']
            blocks.append([z[k][ok] for k in ['attack','legal','win','risk','pay','choice','id']])
    ev,leg,win,risk,pay,chosen,ids=[np.concatenate(b) for b in zip(*blocks)]
    assert (ids[:,0]==np.array(cfg['source_ids'])[g]).all() and (ids[:,1]==d['event'][keep]).all()
    n=len(g);ii=np.arange(n)
    assert n==437899
    totals=pay.sum(1)
    np.testing.assert_equal(totals,risk[:,3])
    ev=ev.astype('d')
    attack=best(ev,leg,win)
    base=ev[ii,attack]
    def pick(level,gamma):
        return best(ev-gamma*risk[:,level].astype('d'),leg,win)
    for l in range(4):
        np.testing.assert_equal(pick(l,1.),chosen[:,l])
    a,b,c,o=chosen.T
    def give(action):return base-ev[ii,action]
    def payfor(action):return totals[ii,action]
    def cost(action):return give(action)+payfor(action)
    def match(level,target):
        low,high=0.,4.
        for _ in range(23):
            gamma=(low+high)*.5
            act=pick(level,gamma)
            if give(act).mean()<target: low=gamma
            else: high=gamma
        assert abs(give(act).mean()-target)<.01
        return act,gamma
    print('games, positions, no dangerous discard',len(set(g)),n,(totals.max(1)==0).sum(),flush=True)
    rng=np.random.default_rng(20261223)
    W=np.zeros((3000,1030))
    for sel in (True,False):
        ix=np.unique(d['game'][d['selected']==sel])
        W[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(W))
    def summarize(x):
        v=np.bincount(g,weights=x,minlength=1030)
        return np.r_[x.sum(),W@v]
    def report(k,x):
        print(k, np.round([x[0],*np.quantile(x[1:],[.025,.975])],5),flush=True)
    one=summarize(np.ones(n))
    for tag,action in zip(['attack','base','bag','sequence','known'],[attack,a,b,c,o]):
        print(tag,'foregone, potential, total',give(action).mean(),payfor(action).mean(),cost(action).mean(),flush=True)
    for name,u,v in [('bag',a,b),('sequence',b,c),('history',a,c)]:
        delta=cost(u)-cost(v)
        changed=u!=v
        assert (delta[~changed]==0).all()
        report(name+' switch',summarize(changed)/one)
        report('net per decision',summarize(delta)/one)
        report('net per switch',summarize(delta)/summarize(changed))
        report('avoided',summarize(payfor(u)-payfor(v))/one)
        report('extra attack cost',summarize(give(v)-give(u))/one)
    report('fraction of residual gap',summarize(cost(a)-cost(c))/summarize(cost(a)-cost(o)))
    for tag,anchor in [('base',a),('sequence',c)]:
        target=give(anchor).mean()
        acts=[]
        for level in range(3):
            action,coef=(anchor,1.) if np.array_equal(anchor,chosen[:,level]) else match(level,target)
            acts.append(action)
            print('anchor',tag,level,'gamma, cost, potential',coef,give(action).mean(),payfor(action).mean(),flush=True)
        report('matched saving',summarize(payfor(acts[0])-payfor(acts[-1]))/one)
if __name__=='__main__':run()
