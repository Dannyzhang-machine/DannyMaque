"""Equal one- and two-seat marginals. Use exact rational arithmetic for the analytic example."""
from kuhn_exact import *
from kuhn_mechanism import REPORT
from fractions import Fraction
from math import comb
from collections import Counter
import json

# A roster is uniformly permuted before play; observationally identical actions
# remain hidden. Units are rank advantages, higher is better.
def laws(group):
    H=[(x,)*3 for x in group]
    D=[t for t in it.product(group,repeat=3) if len(set(t))==3]
    R=[t for t in it.product(group,repeat=3) if len(set(t))==2]
    Z=H*3+D
    assert len(Z)==len(R)==36
    for i,j in it.combinations(range(3),2):
        assert Counter((t[i],t[j]) for t in Z)==Counter((t[i],t[j]) for t in R)
    return H,D,R,Z

def pair_eq(co,rule,low):
    groups=list(it.combinations(range(7),4))
    stats=[]
    fixed_values=fixed(co,rule)
    for grp in groups:
        H,D,R,Z=laws(grp)
        get=lambda x:[OID[k] for k in x]
        x,y=co[get(Z)].sum(0),co[get(R)].sum(0)
        vx,vy=fixed_values[:,get(Z)].sum(1),fixed_values[:,get(R)].sum(1)
        den=36*DEN
        res=solve_hidden(x,y,low,den)
        vm=(vx.max()+vy.max()-(vx+vy).max())/(2*den*10000)
        gm=np.ptp(vx-vy)/(den*10000)
        assert 0<=vm<=gm/4+1e-12 and gm<=res['gamma']+1.e-12
        result=dict(types=list(grp),J=res['J'],gamma=res['gamma'],J_menu=vm,gamma_menu=gm)
        # Cost after knowing only the co-occurrence law in a pure H versus D lottery.
        sh=co[get(H)].sum(0)*6
        sd=co[get(D)].sum(0)
        sr=y
        interaction2=3*sh+2*sr-6*sd
        interaction3=3*sh-6*sr+6*sd
        # Let g be any focal deviation. For 4 types, H-D = 1.5 L2 + 0.75 L3
        # after normalizing L2=(H+R)/2-D, L3=(H+2D)/3-R.
        # Verify the identity at the coefficient level after clearing denominators.
        assert np.array_equal(36*(sh-sd),9*interaction2+3*interaction3)
        stats.append(result)
    summary={}
    for k in ['J','gamma','J_menu','gamma_menu']:
        r=np.array([t[k] for t in stats])
        summary[k]=dict(mean=r.mean(),max=r.max(),positive=int((r>1.e-13).sum()),max_group=list(groups[int(np.argmax(r))]))
    return dict(summary=summary,groups=stats)

def parity(rule):
    p=list(it.product([4,5],repeat=3))
    H=[t for t in p if t.count(4)%2==0]
    D=[t for t in p if t.count(4)%2==1]
    for i,j in it.combinations(range(3),2):
        assert Counter((t[i],t[j]) for t in H)==Counter((t[i],t[j]) for t in D)
    co=coefficients(rule)[...,0]
    mats=[co[[OID[t] for t in roster]].sum(0) for roster in [H,D]]
    unrestricted=solve_hidden(mats[0],mats[1],RULES[rule][0],4*DEN)
    exact=[]
    for c in range(5):
        cw=Fraction(comb(c,3),4)
        check=-Fraction(1,2)+2*cw
        def bet(k):
            p=Fraction(comb(c,k),comb(4,k))
            return Fraction(3,2)*p+Fraction(k-4,2)*(1-p)
        bp=(bet(0)+3*bet(2))/4
        bq=(3*bet(1)+bet(3))/4
        def allowed(x):
            return max(x,check) if c>=RULES[rule][0] else check
        gap=(allowed(bp)+allowed(bq))/2-allowed((bp+bq)/2)
        exact.append([check,bp,bq,gap])
        for t,b in enumerate([bp,bq]):
            for seat in range(4):
                assert Fraction(int(mats[t][seat,c,0])*20,4*DEN)==check
                assert Fraction(int(mats[t][seat,c,1])*20,4*DEN)==b
    J=sum(row[-1] for row in exact)/5
    assert J==(Fraction(1,40) if rule=='standard' else 0)
    assert abs(float(J)-unrestricted['J'])<1.e-13
    return dict(even=H,odd=D,by_card=[[str(x) for x in row] for row in exact],J=str(J),details=unrestricted)

def main():
    d={}
    for rule in RULES:
        a=coefficients(rule)
        d[rule]={}
        for ix in [0,1]:
            d[rule][UTYPES[ix]]=pair_eq(a[...,ix],rule,RULES[rule][0])
            row=d[rule][UTYPES[ix]]['summary']
            print(rule,UTYPES[ix],[round(y['mean'],7) for y in row.values()],row['J']['positive'])
    example={r:parity(r) for r in ['standard','restricted']}
    print(example)
    (REPORT/'kuhn_order3.json').write_text(json.dumps(dict(rules=d,parity=example),indent=1,allow_nan=False)+'\n')
if __name__=='__main__': main()
