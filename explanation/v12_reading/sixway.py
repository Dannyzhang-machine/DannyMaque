"""Six distinct policies, all four-player subsets, no training, no access to hidden hands."""
import argparse, collections, itertools, time, os, json
from pathlib import Path
from arena_run import BASE as ROOT, OUT, MODELS, DEV, load_libriichi, boot, torch, np, save, digest
from common import BASE, SP_EV_ROW, SP_WIN_ROW, SP_MAX_EV_ROW, SP_REQ_START, KAN_SELECT_ROW
from pay import reader,load_head,infer,checkpoint
from mjselfplay.evaluate import make_engine
NAMES = ['SP-Open','L1','pi0','DQN','S42','Deep']
GROUPS = list(itertools.combinations(range(6),4))
ORDERS = list(itertools.permutations(range(1,4)))
W = ROOT/'explanation/runs/sixway_a_01'
KEY=0x53697841
def schedule(start, count, seed_base):
    seats=[]; seeds=[]
    for r in range(start,start+count):
        for i,q in enumerate(GROUPS):
            order=ORDERS[(r+i)%6]
            ids=[q[0]]+[q[j] for j in order]
            for t in range(4):
                seats.append(ids[t:]+ids[:t])
                seeds.append((seed_base+r*15+i,KEY))
    return seats,seeds

def discard(o,legal,risk,probs,reach):
    ev=(o[:,SP_EV_ROW]*o[:,SP_MAX_EV_ROW,0:1]*100000.)[:,BASE]
    win=o[:,SP_WIN_ROW][:,BASE]
    outs=o[:,SP_REQ_START:SP_REQ_START+34].sum(2)[:,BASE]
    attack=np.where(ev.max(1,keepdims=True)>0,ev,40*outs)
    score=attack.astype('d')-risk
    ties=legal&(score==np.where(legal,score,-np.inf).max(1,keepdims=True))
    acts=np.where(ties,win,-np.inf).argmax(1)
    ok=True if probs is None else ((1-(1-probs).prod(axis=1)<=.20)&legal).any(1)
    return np.where(reach&ok,37,acts)

class Player:
    engine_type='mortal'
    version=4
    is_oracle=False
    enable_quick_eval=True
    enable_rule_based_agari_guard=False
    gpu_sp=False
    def __init__(self,name,pi,mode):
        self.name,self.pi,self.mode=name,pi,mode
        self.branch_actions_only=mode!='ref'
        self.calls=collections.Counter()
        if name=='L1':
            self.m=reader('L1',True);self.h=load_head('L1',True)
            if mode!='ref':
                from sixway_fast import FastScore
                self.accel=FastScore(self.m,self.h)
    def score(self,obs,m):
        if self.name=='SP-Open':
            return discard(obs,m[:,:37],0.,None,m[:,37])
        if self.mode!='ref':return self.accel(obs,m)
        p,v=infer(self.m,self.h,obs,m)
        return discard(obs,m[:,:37],(p*v).sum(1),p,m[:,37])
    def react_actions(self,obs,masks,inv):
        o=np.asarray(obs);m=np.asarray(masks)
        a=np.full(len(o),-1,dtype='i')
        a[m[:,43]]=43
        kan=o[:,KAN_SELECT_ROW,0]>.5
        dc=m[:,:37].any(1)
        claim=(~dc&m[:,38:43].any(1))|kan
        call=np.flatnonzero((claim|m[:,42]) & (a<0))
        if len(call):
            t=time.perf_counter()
            ca=np.asarray(self.pi.react_actions(o[call],m[call],None))
            use=claim[call]|(ca==42)
            a[call[use]]=ca[use]
            self.calls['pi_sec']+=time.perf_counter()-t
        select=(a<0)&dc
        if select.any():
            ids=np.flatnonzero(select)
            x,y=(o,m) if len(ids)==len(o) else (o[ids],m[ids])
            a[ids]=self.score(x,y)
            self.calls['discards']+=len(ids)
        rem=np.flatnonzero(a<0)
        if len(rem):
            a[rem]=np.where(m[rem,45],45,np.where(m[rem,44],44,m[rem].argmax(1)))
        assert m[np.arange(len(m)),a].all()
        return a.tolist()
    def react_batch(self,o,m,inv):
        a=self.react_actions(o,m,inv)
        return a,np.zeros((len(a),46)).tolist(),np.asarray(m).tolist(),[True]*len(a)

class Timer:
    def __init__(self,bot):
        self.bot=bot; self.times=collections.Counter()
    def __getattr__(self,k):return getattr(self.bot,k)
    def timed(self,fn,*args):
        start=time.perf_counter()
        result=fn(*args)
        self.times['seconds']+=time.perf_counter()-start
        self.times['calls']+=1
        self.times['rows']+=len(args[0])
        return result
    def react_batch(self,*args):return self.timed(self.bot.react_batch,*args)
    def react_actions(self,*args):return self.timed(self.bot.react_actions,*args)

def players(mode):
    bots={n:make_engine(MODELS[n],torch.device(DEV),n) for n in NAMES[2:]}
    for bot in bots.values(): bot.branch_actions_only=mode!='ref'
    bots.update({n:Player(n,bots['pi0'],mode) for n in NAMES[:2]})
    return [Timer(bots[n]) for n in NAMES]

def play(table,bots,start,count,seed_base):
    s,k=schedule(start,count,seed_base)
    for b in bots:b.times.clear()
    for b in bots[:2]:b.calls.clear()
    ts=time.perf_counter()
    if bots[0].mode=='pool':
        from sixway_group import Pooled
        group=Pooled(bots,s)
        raw=table.play_with_stats([group]*3+bots[3:],s,k)
    else:
        raw=table.play_with_stats(bots,s,k)
    elapsed=time.perf_counter()-ts
    assert len(raw)==len(s) and all(sum(r[0])==100000 and sorted(r[1])==[0,1,2,3] for r in raw)
    timing={b.name:dict(b.times) for b in bots}
    for b in bots[:2]: timing[b.name].update(b.calls)
    return dict(timing=timing,seconds=elapsed,start=start,rounds=count,results=[(list(p),list(r),k,d,st) for p,r,k,d,st in raw])
def bench(mode,n,name):
    boot()
    bots=players(mode)
    tab=load_libriichi().arena.Table()
    for phase,count in [('cold',1),('timed',n)]:
        if not count:continue
        a=play(tab,bots,0,count,627000000+(phase=='timed')*100000)
        print(time.ctime(),phase,round(len(a['results'])/a['seconds'],3),'matches/s',json.dumps(a['timing']),flush=True)
        save(W/'bench'/f'{name}_{phase}.json',a)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode')
    p.add_argument('n',type=int)
    p.add_argument('name')
    a=p.parse_args()
    bench(a.mode,a.n,a.name)
