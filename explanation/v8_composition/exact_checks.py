"""Independent validation for 4-player Kuhn.
1. Enumerate all 256 pure contingent plans for a given seat and card.
2. For one nontrivial case compare a separate forward recursion over actions and
   physical seats to each of the 256 payoffs, including the unrestricted best response.
3. Check conditional bet arithmetic, and the exact rank vs chip change.
"""
from pathlib import Path
import json
import numpy as np
import itertools as it
import kuhn_exact as k
from kuhn_mechanism import REPORT

# bits: open a bet, then choices when rel=1 (4 prefixes), rel=2 (2), rel=3 (1).
def vectors(s):
    rows=[]
    for bits in it.product([0,1],repeat=8):
        row=[1-bits[0],bits[0]]
        for j,pos in enumerate([1]*4+[2]*2+[3],start=1):
            reachable=int((s+pos)>=4 or not bits[0])
            row += [reachable*(1-bits[j]),reachable*bits[j]]
        rows.append(row)
    return np.array(rows,dtype='i8')

def enumerate_plans(A,low):
    shape=A.shape[:-3]
    out=np.zeros(shape,dtype='i8')
    for s in range(4):
        w=vectors(s)
        p=A[...,s,:,:]@w.T
        out+=p[...,:low,:128].max(-1).sum(-1)
        out+=p[...,low:,:].max(-1).sum(-1)
    return out

def forward(group,mode,s,c,low_opp=0,fee=0):
    # No counterfactual reach coefficients are used. Work with one active
    # action tree branch at a time. Pick four deterministic opponent types.
    assert group==(2,3,4,5)
    versions=[(t,)*3 for t in group] if mode=='H' else list(it.permutations(group,3))
    choices=np.array(list(it.product([0,1],repeat=8)))
    value=np.zeros((256,4),dtype='i8')
    totals=0
    for q in versions:
        who=list(q[:s])+[None]+list(q[s:])
        for deal in it.permutations(range(5),4):
            if deal[s]!=c:continue
            totals+=1
            def act(i,kind):
                if kind=='bet':return (who[i]==2 or (who[i]==3 and deal[i]==4)) and deal[i]>=low_opp
                return (who[i] in (2,4)) or (who[i]==3 and deal[i]==4)
            def close(plan_ids,bettor,live):
                if not len(plan_ids):return
                score=[-4]*4
                if bettor is None:
                    alive=list(range(4))
                else:
                    alive=live
                    for i in alive: score[i]-=4
                winner=max(alive,key=lambda i:deal[i])
                score[winner]-=sum(score)
                if bettor is not None:score[bettor]-=fee
                # Rank advantage based on pair counts. Exact quarter units.
                v=2*sum((score[s]>t)-(score[s]<t) for t in score)
                value[plan_ids]+=np.array([v,score[s],int(s==bettor and len(alive)==1),
                    int(s==bettor)*(len(alive)-1)])
            def respond(ids,b,vals):
                if len(vals)==3:
                    close(ids,b,[b]+[(b+z+1)%4 for z,t in enumerate(vals) if t])
                    return
                i=(b+1+len(vals))%4
                if i!=s:
                    respond(ids,b,vals+[bool(act(i,'call'))])
                else:
                    bit={0:7,1:5,2:1}[len(vals)]
                    if vals: bit+=int(vals[0])
                    if len(vals)==2:bit+=2*int(vals[1])
                    for decision in [0,1]:
                        respond(ids[choices[ids,bit]==decision],b,vals+[decision])
            def open_action(ids,i):
                if i==4:
                    close(ids,None,[])
                elif i==s:
                    respond(ids[choices[ids,0]>0],i,[])
                    open_action(ids[choices[ids,0]==0],i+1)
                elif act(i,'bet'):
                    respond(ids,i,[])
                else:open_action(ids,i+1)
            open_action(np.arange(256),0)
    return value,totals

def run():
    checked=0
    forward_n=0
    example={}
    group=(2,3,4,5)
    for rule in k.RULES:
        co=k.coefficients(rule)
        T=k.aggregate(co)
        for ix in (0,1):
            A=T[...,ix]
            for low in [0,3]:
                if rule.startswith('retuned') and low!=k.RULES[rule][0]:continue
                allh=[A[k.MULTI.index((j,j,j))] for j in range(7)]
                other=np.stack([sum(allh[j] for j in x) for x in k.MULTI])
                subset=[(x,tuple(it.combinations(x,3))) for x in it.combinations(range(7),4)]
                u=np.array([sum(allh[j] for j in x) for x,_ in subset])
                v=np.array([sum(A[k.MULTI.index(t)] for t in sets) for _,sets in subset])
                joins=np.concatenate([A,u,v,u+v,u-v,v-u,3*A-other,other-3*A])
                # With 256 orientations at <= 24*DEN in the largest rows, int64 stays safe.
                assert np.max(abs(joins))<10**15
                np.testing.assert_array_equal(k.br(joins,low), enumerate_plans(joins,low))
                checked+=len(joins)
        if rule=='standard':
            for mode in ['H','D']:
                idxs=[k.OID[(j,j,j)] for j in group] if mode=='H' else [k.OID[o] for o in it.permutations(group,3)]
                sums=co[idxs].sum(0)
                for s,c in it.product(range(4),range(5)):
                    a,n=forward(group,mode,s,c)
                    assert n==24*len(idxs)
                    numerator=vectors(s)@sums[s,c,:,:2]
                    np.testing.assert_array_equal(a[:,:2]*200**3,numerator)
                    forward_n+=len(a)
                    if s==0 and c==0:
                        check=a[:128,:2].max(axis=0)/(n*4)
                        bet=a[128,:2]/(n*4)
                        agg=dict(check_rank=check[0],bet_rank=bet[0],check_chips=check[1],bet_chips=bet[1],
                                 all_fold=a[128,2]/n,expected_calls=a[128,3]/n)
                        np.testing.assert_allclose(bet[0],3.5*agg['all_fold']-2+.5*agg['expected_calls'])
                        np.testing.assert_allclose(bet[1],5*agg['all_fold']-2)
                        example[mode]=agg
    np.testing.assert_allclose([example[m]['all_fold'] for m in ['H','D']],[5/16,0])
    np.testing.assert_allclose([example[m]['expected_calls'] for m in ['H','D']],[27/16,27/16])
    out=dict(checked_optima=checked,forward_plan_returns=forward_n,conditional=example)
    print(out,flush=True)
    (REPORT/'kuhn_checked.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
