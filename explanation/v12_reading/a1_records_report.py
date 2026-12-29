"""Summaries of a1_records output. Everything here comes from the records with hands visible."""
import json, glob, os, sys
import numpy as np
from collections import defaultdict
O = os.path.expanduser('~/mnt/DannyMaque/explanation/runs/a_20261221/records_v1')
rows, deals, games = [], [], set()
for p in sorted(glob.glob(O + '/w*.jsonl')):
    for l in open(p):
        x = json.loads(l)
        if 'game_done' in x: games.add(x['game_done'])
        elif 'dealin' in x: deals.append(x['dealin'])
        else: rows.append(x)
print('games', len(games), 'decisions', len(rows), 'dealins', len(deals))
BUCK = [(1,3),(4,6),(7,9),(10,12),(13,15),(16,30)]
def b(t):
    for i,(lo,hi) in enumerate(BUCK):
        if lo <= t <= hi: return i
lab = [f'{lo}-{hi}' if hi < 30 else f'{lo}+' for lo,hi in BUCK]
G = defaultdict(list)
for r in rows: G[b(r['turn'])].append(r)
def pct(x): return f'{100*np.mean(x):5.1f}' if len(x) else '  -  '
print('\n# 1 threat landscape by own turn')
print('turn   n      tenpai/opp  P(>=1 tp)  of tenpai: riichi dama open  P(dangerous tile exists) frac cands dangerous')
for i in range(6):
    R = G[i]; st = np.array([r['opp_st'] for r in R])
    tp = st > 0
    comp = [np.mean(st[tp] == k) for k in (1,2,3)] if tp.any() else [0,0,0]
    print(f'{lab[i]:6} {len(R):6} {tp.mean():9.3f} {pct(tp.any(1))} {100*comp[0]:6.1f} {100*comp[1]:5.1f} {100*comp[2]:5.1f}  {pct([r["ndanger"]>0 for r in R])}  {pct([r["ndanger"]/r["ncand"] for r in R])}')
# tenpai that cannot ron (no yaku or furiten) among tenpai opps
st = np.array([o for r in rows for o in r['opp_st']]); fur = np.array([o for r in rows for o in r['opp_fur']])
legal = np.array([o for r in rows for o in r['opp_legal']])
print('\nshare of tenpai opp-decisions that are furiten by type riichi/dama/open:', [round(float(fur[st==k].mean()),3) for k in (1,2,3)])

print('\n# 2 where the danger mass comes from (sum over decisions of expected loss if a uniformly random legal tile were cut)')
mass = defaultdict(float); cnt = defaultdict(int)
for r in rows:
    pass
# need per-opponent split: approximate via rdanger/hdanger counts
for i in range(6):
    R = G[i]
    rd = sum(sum(r['rdanger'])/r['ncand'] for r in R); hd = sum(sum(r['hdanger'])/r['ncand'] for r in R)
    print(f'{lab[i]:6} riichi-sourced {rd/len(R)*100:5.2f}%  hidden(dama/open)-sourced {hd/len(R)*100:5.2f}%  of random-cut danger')

print('\n# 3 attack vs defense, per decision')
print('turn  P(atk tile dangerous)  |given danger exists  P(safe tile same shanten | atk dangerous)  uke kept by best safe same-shanten  P(no safe tile | atk dangerous)')
for i in range(6):
    R = G[i]; D = [r for r in R if r['atk_danger'] > 0]
    ratio = [r['safe_same_uke']/r['best_uke'] for r in D if r['nsafe_same'] and r['best_uke']>0]
    print(f'{lab[i]:6} {pct([r["atk_danger"] for r in R])}  {pct([r["atk_danger"] for r in R if r["ndanger"]])}  {pct([r["nsafe_same"]>0 for r in D])}  {np.median(ratio) if ratio else float("nan"):5.2f}  {pct([r["nsafe"]==0 for r in D])}  n={len(D)}')
print('\nby own shanten (min after discard), decisions where atk tile dangerous:')
for s in (0,1,2,3):
    D = [r for r in rows if r['atk_danger']>0 and min(r['minsh'],3)==s]
    A = [r for r in rows if min(r['minsh'],3)==s]
    print(f' sh{s}{"+" if s==3 else ""}: P(atk danger) {pct([r["atk_danger"] for r in A])}  safe same-sh exists {pct([r["nsafe_same"]>0 for r in D])}  human played atk tile {pct([r["act_atk"] for r in D])}  human dealt in {pct([r["dealt"] for r in D])}  n={len(D)}')

print('\n# 4 loss sizes of legal deal-in tiles by source type (per dangerous candidate, value summed over opps)')
by = defaultdict(list)
for r in rows:
    tps = set(r['opp_st'])
    for c,l,rd,hd in zip(r['cands'], r['losses'], r['rdanger'], r['hdanger']):
        if l>0:
            by['riichi only' if rd and not hd else ('hidden only' if hd and not rd else 'both')].append(l)
for k,v in by.items():
    v=np.array(v); print(f' {k:12} n={len(v):7} mean {v.mean():6.0f} median {np.median(v):6.0f} p90 {np.percentile(v,90):6.0f} share>=8000 {100*(v>=8000).mean():4.1f}%')
dl = np.array([d[7] for d in deals]); wt = np.array([d[5] for d in deals]); wo = np.array([d[6] for d in deals])
print(' actual deal-ins: n', len(deals), 'into riichi', pct(wt==1), 'into open', pct((wt==0)&(wo>0)), 'into dama', pct((wt==0)&(wo==0)))
for name,m in [('riichi',wt==1),('open',(wt==0)&(wo>0)),('dama',(wt==0)&(wo==0))]:
    print(f'   {name:6} mean paid {dl[m].mean():6.0f} median {np.median(dl[m]):6.0f}')

print('\n# 5 public features vs riichi: candidate class -> legal danger vs riichi opps (decisions facing >=1 riichi, actor not in riichi)')
C = defaultdict(lambda:[0,0])
for r in rows:
    if 1 not in r['opp_st'] and not any(r['opp_st'][j]==0 and False for j in range(3)): pass
    for c,cl,rd in zip(r['cands'], r['cls'], r['rdanger']):
        if cl<0: continue
        C[cl][0]+=1; C[cl][1]+=rd
names={0:'genbutsu',1:'suji',2:'honor',3:'non-suji'}
tot=sum(v[0] for v in C.values())
for k in sorted(C): print(f' {names[k]:9} share of candidates {100*C[k][0]/tot:5.1f}%  danger rate {100*C[k][1]/max(C[k][0],1):5.2f}%')

print('\n# 6 how visible is tenpai? non-riichi opponents: P(tenpai) by open melds and turn')
print('turn   0 melds(dama)  1 meld  2+ melds   | riichi share of all tenpai opps')
for i in range(6):
    R = G[i]; out=[]
    for k in (0,1,2):
        v=[st>0 for r in R for st,op in zip(r['opp_st'],r['opp_open']) if st!=1 and (op==k if k<2 else op>=2)]
        out.append(pct(v))
    st=np.array([s for r in R for s in r['opp_st']])
    print(f'{lab[i]:6} {out[0]:>8} {out[1]:>8} {out[2]:>8}      {pct(st[st>0]==1)}')

print('\n# 7 strict conflict: every attack-best tile is dangerous')
for s in (0,1,2,3):
    D=[r for r in rows if r['atk_danger']==1 and min(r['minsh'],3)==s]
    A=[r for r in rows if min(r['minsh'],3)==s]
    ratio=[r['safe_same_uke']/r['best_uke'] for r in D if r['nsafe_same'] and r['best_uke']>0]
    extra=[r['safe_min_sh']-r['minsh'] for r in D if r['nsafe']]
    print(f' sh{s}: share of decisions {pct([r["atk_danger"]==1 for r in A])}  safe same-sh {pct([r["nsafe_same"]>0 for r in D])}  ukeire kept median {np.median(ratio) if ratio else float("nan"):.2f} mean {np.mean(ratio) if ratio else float("nan"):.2f}  safe needs +1 shanten {pct([e>=1 for e in extra])}  n={len(D)}')

print('\n# 8 deal-in exposure ladder: share of decisions where the cut tile is a legal deal-in')
print('turn   random legal cut  attack-best cut  human cut   best safe exists   human actual deal-in')
for i in range(6):
    R=G[i]
    print(f'{lab[i]:6} {pct([r["ndanger"]/r["ncand"] for r in R]):>8} {pct([r["atk_danger"] for r in R]):>12} {pct([r["act_danger"] for r in R]):>12} {pct([r["nsafe"]>0 for r in R]):>12} {pct([r["dealt"] for r in R]):>12}')
print('\n human, given >=1 tenpai opp: cut dangerous', pct([r['act_danger'] for r in rows if max(r['opp_st'])>0]),
      ' | facing riichi', pct([r['act_danger'] for r in rows if 1 in r['opp_st']]),
      ' | tenpai opps all hidden', pct([r['act_danger'] for r in rows if max(r['opp_st'])>0 and 1 not in r['opp_st']]))
print(' human kept attack-best tile: no tenpai opp', pct([r['act_atk'] for r in rows if max(r['opp_st'])==0]),
      ' riichi present', pct([r['act_atk'] for r in rows if 1 in r['opp_st']]),
      ' hidden tenpai only', pct([r['act_atk'] for r in rows if max(r['opp_st'])>0 and 1 not in r['opp_st']]))

print('\n# 9 actual deal-ins: what was the dealer doing?')
R={r['rid']:r for r in rows}
dd=[(d,R.get(d[8])) for d in deals]
known=[(d,r) for d,r in dd if r]
print(' deal-ins from decisions in table:', len(known), 'of', len(deals), '(rest: dealer already in riichi)')
for s in (0,1,2,3):
    k=[(d,r) for d,r in known if min(r['minsh'],3)==s]
    print(f'  dealer shanten after cut {s}: {100*len(k)/len(known):5.1f}%  cut was attack-best {pct([r["act_atk"] for d,r in k])}  a safe same-sh tile existed {pct([r["nsafe_same"]>0 for d,r in k])}')
hid=[(d,r) for d,r in known if d[5]==0]
print(' into hidden tenpai: winner had been tenpai for median', np.median([r['opp_since'][(d[3]-d[2])%4-1] for d,r in hid if r['opp_since'][(d[3]-d[2])%4-1]>=0]), 'own discards')

print('\n# 10 human avoidance scales with how visible the threat is (share of decisions cutting a legal deal-in tile)')
def grp(name,f):
    R=[r for r in rows if f(r)]
    rc=np.mean([r['ndanger']/r['ncand'] for r in R]); at=np.mean([r['atk_danger'] for r in R]); hu=np.mean([r['act_danger'] for r in R])
    print(f' {name:30} n={len(R):6} random {100*rc:5.2f}  attack-best {100*at:5.2f}  human {100*hu:5.2f}  human/attack {hu/at:.2f}')
grp('riichi on table',lambda r:1 in r['opp_st'])
grp('open tenpai, 2+ melds shown',lambda r:any(s==3 and o>=2 for s,o in zip(r['opp_st'],r['opp_open'])) and 1 not in r['opp_st'])
grp('open tenpai, 1 meld shown',lambda r:any(s==3 and o==1 for s,o in zip(r['opp_st'],r['opp_open'])) and 1 not in r['opp_st'] and not any(s==3 and o>=2 for s,o in zip(r['opp_st'],r['opp_open'])))
grp('dama tenpai only',lambda r:max(r['opp_st'])>0 and set(r['opp_st'])<={0,2})
