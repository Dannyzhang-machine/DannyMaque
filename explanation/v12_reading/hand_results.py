"""Paired inference on first opportunities in each hand, clustered by hanchan."""
from hand_paths import *
from types import SimpleNamespace
d=SimpleNamespace(**np.load(A/'decisions.npz'))
e=np.load(A/'events.npz')
v=e['views']
g,h,j,a,t,c,r,accepted,draw,sh,w,same,start,prev=e['turns'].T
assert np.array_equal(d.game,v[:,0,0]) and np.array_equal(d.event,v[:,0,2]) and np.array_equal(d.actor,v[:,0,3])
assert np.array_equal(d.ready,(v[:,:,9]>=0).sum(1)) or np.all((v[:,:,9]>=0).sum(1)<=d.ready)
def first(ids,m):
    x=np.flatnonzero(m)
    out=np.zeros(len(m),bool)
    out[x[np.unique(ids[x],return_index=True)[1]]]=1
    return out
def report(label,m,**kw):
    rec=dict(n=int(m.sum()))
    for k,z in kw.items():
        rec[k]=round(float(np.mean(z[m])),5) if m.any() else None
    print(label,rec)
def flags(m):return (m>0).astype(int)
gids=g.astype('i8')*100000+h
print('hands with discards',len(np.unique(gids)), 'longest event',h.max());assert h.max()<100000
seat=gids*4+a
enter=(w>0)&(prev==0)
fst=first(seat,enter)
declared_later=np.isin(seat,np.unique(seat[(r>0)&(w>0)]))
atfirst=first(gids,enter)
for name,m in [('first_table',atfirst),('first_player',fst),('all_entries',enter),('not_riichi',fst&(r==0))]:
    report(name,m,immediate=r,opened=c>0,eventually=declared_later,turn=t)
report('continued_hidden', (prev>0)&(accepted==0),lost=w==0,wait_change=(w>0)&(same==0),same=same)
# Follow the first uninterrupted tenpai episode for each player-hand.
episode=seat*100000+start
later=np.isin(episode,np.unique(episode[(r>0)&(w>0)]))
report('first_hidden',fst&(r==0),eventual_declaration_in_spell=later)
report('first_closed_hidden',fst&(r==0)&(c==0),eventual_declaration_in_spell=later)
pid=(d.game.astype('i8')*100000+d.hand)*4+d.actor
allpos=d.turn>=0
R=d.ready>0;H=d.threats>0;Z=d.price>0;F=~d.fallback
assert not (H&~R).any() and not (Z&~H).any()
first_ready=first(pid,R);first_hit=first(pid,H);first_price=first(pid,Z)
for name,m in [('first',first(pid,allpos)),('first_ready',first_ready),('first_hit',first_hit),('first_price',first_price),('first_forced_cost',first(pid,d.allbest&F))]:
    report(name,m,hidden=d.ri==0,unannounced=d.declared==0,open_hit=d.open_hit>0,at_risk=H,attack_exposed=Z,multiple=d.ready>1)
for key,m in [('ready',R),('threat',H),('attack',Z),('conflict',d.allbest&F)]:
    any_dec=np.unique(pid[m])
    print('entire',key,len(any_dec),'never_any_riichi_when_exposed',len(any_dec)-len(np.unique(pid[m&(d.ri>0)])),
          'never_declared_threat',len(any_dec)-len(np.unique(pid[m&(d.declared>0)])))
def by(key):return np.array([getattr(d,key+str(i)) for i in range(3)]).T
seat_hit=by('seat');tile=by('known');pair=by('both')
def detail(label,m):
    res=dict(n=int(m.sum()),games=len(np.unique(d.game[m])))
    for k,x in [('seat',seat_hit),('tile',tile),('pair',pair),('direct',by('direct')),('chance',d.random_b[:,None]),('num',d.num[:,None]),('bad',d.bad[:,None])]:
        res[k]=np.round(x[m].mean(0),4).tolist()
    print(label,res)
single=(d.ready==1)
quiet=d.ri==0
silent=single&quiet
exposed=silent&H
primary=first(pid,exposed)
for key,m in [('primary',primary),('earliest',first_hit&exposed),('allhidden',exposed),('open',primary&(d.open_t>0)),('closed',primary&(d.open_t==0)),('declared',first(pid,single&H&~quiet)),('early',primary&(d.turn<=6)),('middle',primary&(d.turn>6)&(d.turn<=12)),('late',primary&(d.turn>12))]:
    detail(key,m)
for name,m in [('first_silent',first(pid,silent)),('first_single',first(pid,single)),('first_quiet_allsame',first(pid,silent&(d.open==0))),('first_single_atrisk',first(pid,single&H))]:
    print(name,m.sum(),seat_hit[m].mean(0))
# Equal-budget alerts across ALL quiet decisions. No conditioning on tenpai to choose alerts.
for ph,m in [('early',d.turn<=6),('middle',(d.turn>=7)&(d.turn<=12)),('late',d.turn>=13),('overall',allpos)]:
    ix=np.flatnonzero(m&quiet)
    for frac in (.1,.25):
        a=round(len(ix)*frac)
        print('alert',ph,frac,len(ix),round(R[ix].mean(),4),[round(float(R[ix[np.argsort(-x[ix],kind='stable')[:a]]].mean()),4) for x in by('pt').T])
for label,m in [('full',F),('first_atrisk',first(pid,H&F)),('first_attack',first(pid,F&Z)),('first_conflict',first(pid,d.allbest&F)),('with_safe',F&~Z),('hidden',F&quiet),('riichi',F&~quiet)]:
    report(label,m,attackloss=d.price,opportunity=d.gain,oracle_cost=d.oracle_cost)
    for s in ['','safe']:
        bill=by('bill'+s);give=by('give'+s);reg=by('regret'+s)
        print(s,'hit,paid,sacrifice,regret',*[np.round(x[m].mean(0),4) for x in [bill>0,bill,give,reg]])
# Time from the first observed unannounced tenpai until the same seat is seen again.
# To hold the true status and meld cues fixed, match consecutive decisions
# of the same observer. Not an estimate over hands ending before observation 3.
rng=np.random.default_rng(20261222)
draws=np.zeros((2000,1030))
for group in (True,False):
    ix=np.unique(d.game[d.selected==group])
    draws[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=2000)
def interval(name,ix,values):
    if ix.dtype==bool:ix=np.flatnonzero(ix)
    gg=d.game[ix]; n=np.bincount(gg,minlength=1030)
    val=np.stack([np.bincount(gg,weights=col,minlength=1030) for col in values.T],1)
    est=val.sum(0)/len(ix)
    z=(draws@val)/(draws@n)[:,None]
    def ci(z):return np.quantile(z,[.025,.975],axis=0).T.round(4).tolist()
    print(name,len(ix),est.round(4).tolist(),ci(z), 'increments',ci(np.diff(z,axis=1)), 'net',ci(z[:,-1]-z[:,0]))
print('===paired===')
for name,m in [('first unannounced',first(pid,silent)),('all closed',first(pid,silent&(d.open==0))),('one open',first(pid,silent&(d.open==1))),('two plus open',first(pid,silent&(d.open>=2)))]:
    interval(name,m,seat_hit[m])
for name,m in [('undisclosed',first_hit&exposed),('allclosed',first_hit&exposed&(d.open==0)),('riichi',first_hit&single&~quiet),('all single',first_hit&single)]:
    interval(name+' who',m,seat_hit[m])
    interval(name+' which',m,tile[m])
    interval(name+' non-own',m,by('declaredguess')[m])
    print('random',d.random_b[m].mean(), 'avg menu',d.num[m].mean())
# Check stability of all three opponent meld counts and the true ready spell
# at every intervening observation. Require at least 2 new discards by target.
idx=np.arange(len(pid))
target=v[idx,d.opp]
missing=silent&(target[:,9]<0)
print('missing start',missing.sum(),target[missing][:4])
print('all ready with no preceding discard', (missing&(target[:,5]<0)).sum())
spell=(pid*4+d.opp)*100000+target[:,9]
sort=np.argsort(pid,kind='stable')
rank=np.argsort(sort)
for span in [1,2,3]:
    loc=sort[(rank[:,None]+np.arange(span+1)).clip(max=len(pid)-1)]
    stable=(silent[loc]&(spell[loc]==spell[:,None])&(d.open[loc]==d.open[:,None])).all(1)
    stable&=(v[loc[:,0],:,6]==v[loc[:,-1],:,6]).all(1)
    stable&=(np.diff(target[loc,5],axis=1)>0).all(1)
    base=first(pid,silent)&stable&~missing
    for label,m in [('same',base),('closed',base&(d.open==0)),('visible',base&(d.open>0))]:
        left=loc[m,0];right=loc[m,-1]
        print('tracked',span,label,len(left),seat_hit[left].mean(0).round(4),seat_hit[right].mean(0).round(4))
        if span==2:
            interval('change '+label,left,seat_hit[right]-seat_hit[left])
            interval('change P '+label,left,by('pttrue')[right]-by('pttrue')[left])
# Paired choices, including no actual danger. Avoid counting one hand many times.
for label,m in [('first eligible',first(pid,F)),('first danger',first(pid,H&F)),('first conflict',first(pid,F&d.allbest)),('all',F),('hidden',quiet&F),('declared',~quiet&F)]:
    interval(label+' risk',m,(by('bill')[m]>0).astype(float))
    interval(label+' gap',m,by('regret')[m])
    interval(label+' fixed safe',m,by('regretsafe')[m])
    print('attack ron',Z[m].mean(), 'defense cost',by('give')[m].mean(0))
# Separate overcaution from failure to avoid a real loss.
for name,m in [('no threat',~H&F),('danger elsewhere',H&~Z&F),('attack danger',Z&F),('first conflict',first(pid,F&d.allbest))]:
    print(name,m.sum(), 'gaps',by('regret')[m].mean(0),'contrib',by('regret')[m].sum(0)/F.sum(),'safe recommended',(by('bill')[m]==0).mean(0))
print('no_start',((v[:,:,9]<0).sum(1)!=3-d.ready).sum())
print('hands',len(np.unique(pid)), 'in points',len(np.unique(pid[F])), 'any first F',len(np.unique(pid[F&H])), 'non forced safe', (first(pid,F&d.allbest)&(d.bad==d.num)).sum())
print('===final checks===')
frame=first(pid,silent)
for name,m in [('a',frame&(d.open==0)),('b',frame&(d.open==1)),('c',frame&(d.open>1))]:
    interval('first '+name,m,seat_hit[m])
    print('ready is open',np.mean(d.open_t[m]>0))
for name,m in [('unannounced',first_hit&silent),('declared',first_hit&single&~quiet),('multiple',first_hit&~single),('any',first_hit),('unannounced_points',first_hit&silent&F),('declared_points',first_hit&single&~quiet&F),('points',first_hit&F),('canavoid',first(pid,F&d.allbest&(d.bad<d.num)))]:
    print(name,m.sum(),'attack',Z[m].mean(),'random',d.random_b[m].mean(),'mean choices',d.num[m].mean(),'mean dangers',d.bad[m].mean())
    interval('recommend risk',m,(by('bill')[m]>0).astype(float))
    if np.all(F[m]):
        interval('sacrifice',m,by('give')[m])
        interval('loss',m,by('bill')[m].astype(float))
        interval('gap',m,by('regret')[m])
        print('any loss by L0, saved by L1', ((by('bill')[m,0]>0)&(by('bill')[m,2]==0)).sum(),'reverse', ((by('bill')[m,0]==0)&(by('bill')[m,2]>0)).sum())
    if np.all(single[m]):
        interval('target',m,tile[m])
# Hand start before any discard, incl. initial tenpai. Count hands without a discard.
outcomes=Counter(); nodrop=Counter();initial=0; ng=0
with tarfile.open(D/'test.tar') as ar:
    for file in ar:
        raw=zstd.ZstdDecompressor().stream_reader(ar.extractfile(file)).read()
        for line in raw.splitlines():
            ev=json.loads(line)
            if ev['type']=='start_kyoku':drops=0;ng+=1;why='unknown'
            if ev['type']=='dahai':drops+=1
            if ev['type'] in ('hora','ryukyoku'):why=ev['type']
            if ev['type']=='end_kyoku':
                outcomes[why]+=1
                if not drops:nodrop[why]+=1
print('outcomes',outcomes,nodrop,ng)
assert ng==sum(outcomes.values())==len(np.unique(gids))+sum(nodrop.values())
assert np.all(target[missing,5]<0)
print('full count',first_hit.sum(),(first_hit&quiet).sum(),(first_hit&(d.declared==0)).sum())
# Report stages on first encounters (not repeated draws), and across the same
# tenpai starts under stable public melds. Include turn zero only in full totals.
for phase,phase_mask in [('1-6',(d.turn>=1)&(d.turn<=6)),('7-12',(d.turn>=7)&(d.turn<=12)),('13+',d.turn>=13)]:
    print('STAGE',phase)
    for key,mask in [('who',frame),('closed',frame&(d.open==0)),('one',frame&(d.open==1)),('several',frame&(d.open>=2))]:
        m=phase_mask&mask
        interval(key,m,seat_hit[m])
    m=phase_mask&first_hit&single
    interval('which',m,tile[m])
    m=phase_mask&first_hit
    print('attack',Z[m].mean())
    interval('recommendation',m,(by('bill')[m]>0).astype(float))
