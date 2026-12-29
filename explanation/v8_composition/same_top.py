"""An exact four-seat rank game, with fixed rankings and fixed pairwise reductions.
Integer weights check every ordered lineup, including repeated programs.
"""
from axis_common import *
from itertools import combinations,product,permutations
from collections import Counter

N=13
LEVELS=np.repeat(np.arange(-2,3),[1,3,5,3,1])
# F is in 1/1000 of a rank, C is a change in probability in thousandths.
def inputs(eps):
    f=90*(LEVELS[:,None]-LEVELS[None,:])
    for k in range(-2,3):
        ids=np.flatnonzero(LEVELS==k)
        for i,j in combinations(range(len(ids)),2):
            x,y=ids[i],ids[j]
            f[x,y]=eps if (j-i)<=len(ids)//2 else -eps
            f[y,x]=-f[x,y]
    c=np.zeros_like(f)
    for i in range(4):
        for j in range(9,13):
            c[i,j]=c[j,i]=120*(-1)**(i+j)
    assert (f+f.T==0).all() and not c.sum(1).any()
    return f,c
def clusters(f):
    # The top remaining layer's uniform strategy ties its own rows and
    # strictly beats all others. Any equilibrium assigns zero mass outside
    # the layer. Uniform maximizes entropy there. Verify each certificate.
    groups=[]
    for level in range(2,-3,-1):
        active=np.flatnonzero(LEVELS<=level)
        top=np.flatnonzero(LEVELS==level)
        score=f[top].sum(0)
        assert not np.any(score[top])
        assert np.all(score[LEVELS<level]>0)
        groups.append(len(top))
    return groups
def physical(f,c):
    # All rankings use mass 6*4*3000. First select an unordered pair uniformly.
    # Winner is first, loser last, and the other two have random middle ranks.
    # In a singleton match modify *only* the singleton's chance of finishing
    # at an extreme, then uniformly assign all remaining ranks to the copies.
    players=np.array(list(product(range(N),repeat=4)))
    denom=72000
    p=np.zeros((len(players),4,4),np.int64)
    for i,j in combinations(range(4),2):
        prob=1500+2*f[players[:,i],players[:,j]]
        assert prob.min()>0 and prob.max()<3000
        for k in range(4):
            if k in [i,j]:
                win=prob if k==i else 3000-prob
                p[:,k,0]+=4*win
                p[:,k,3]+=4*(3000-win)
            else:p[:,k,1:3]+=6000
    for i in range(4):
        others=[k for k in range(4) if k!=i]
        rows=np.flatnonzero((players[:,others]==players[:,others[0],None]).all(1)&
                            (players[:,i]!=players[:,others[0]]))
        a=players[rows,i]; b=players[rows,others[0]]
        t=c[a,b]
        first=750+3*t+f[a,b];last=750+3*t-f[a,b]
        middle=750-3*t
        solo=24*np.column_stack([first,middle,middle,last])
        p[rows,i]=solo
        for j in others:p[rows,j]=(denom-solo)//3
    assert p.min()>0 and np.all(p.sum(2)==denom) and np.all(p.sum(1)==denom)
    return players,p,denom

def run(eps):
    f,c=inputs(eps)
    ids,p,den=physical(f,c)
    # Every output uses the same physical distribution, not just the same winners.
    rows=[]
    for amount in [0,10,20,30,35]:
        utility=np.array([150,50,-50,-150])+amount*np.array([-1,1,1,-1])
        assert (np.diff(utility)<0).all() and utility.sum()==0
        val=p@utility
        assert not val.sum(1).any()
        # Unit 1/1000. Check the formulas on all four seats, not just the focal one.
        u=val*10/den
        assert np.allclose(u.sum(1),0)
        if not amount:
            formula=np.stack([sum(f[ids[:,i],ids[:,j]] for j in range(4) if j!=i) for i in range(4)],1)
            np.testing.assert_array_equal(val*30,formula*den)
        total=val.reshape(N,N,N,N,4)[...,0]
        i,j=np.indices((N,N))
        mm=total[i,j,j,j]
        aa=5*(mm-mm.T)
        bb=15*total[i,i,j,j]
        np.testing.assert_array_equal(aa,f*den)
        np.testing.assert_array_equal(bb,f*den)
        np.testing.assert_array_equal(mm*1000,(f*100-4*amount*c)*den)
        assert np.array_equal(np.sign(mm),np.sign(f))
        m=10*mm/den
        assert np.allclose(m.mean(1),LEVELS*90)
        signal=total.sum((1,2,3))
        if amount==0:ref=signal
        np.testing.assert_array_equal(signal,ref)
        h=(m-m.T)/2
        assert clusters(h)==[1,3,5,3,1]
        rating=h.mean(1)
        g=rating[:,None]-rating[None,:]
        sel=~np.eye(N,dtype=bool)
        e=(m-g)[sel]
        off=h[sel]
        rms=float(np.mean(e*e)**.5/1000)
        circulation=(f-g)[sel]/1000
        role=(m+m.T)[sel]/2000
        np.testing.assert_allclose(rms**2,np.mean(circulation**2)+np.mean(role**2),atol=1e-14)
        # In addition to homogeneous comparisons, project all 13^4 full lineups.
        rankpred=(rating[ids[:,0]]-rating[ids[:,1:]].mean(1))/1000
        full=np.sqrt(np.mean((u[:,0]/1000-rankpred)**2))
        # With uniform iid seats and a zero-sum symmetric outcome, LS ratings
        # equal the means conditional on own type. Check normal equations.
        for i in range(N):
            contrast=(ids[:,0]==i).astype(float)-(ids[:,1:]==i).mean(1)
            assert abs((u[:,0]/1000-rankpred)@contrast)<1.e-8
        rows.append(dict(gamma=amount/100,rewards=utility/100,rms=rms,
           rms_standardized=rms/(utility.std()/100),rms_all_lineups=full,
           normalized_residual_fraction=np.mean(e*e)/np.mean(m[sel]**2),
           max_defect=np.max(abs(e))/1000,example=[m[12,0]/1000,m[0,12]/1000]))
    # Confirm the symmetric rank payoff graph has the indicated shape.
    cycles=sum(1 for i,j,k in combinations(range(N),3)
        if f[i,j]*f[j,k]>0 and f[j,k]*f[k,i]>0)
    return dict(eps=eps/1000,policies=N,ordered_tables=len(ids),layers=clusters(f),
                strict_triangles=cycles,profile=f.tolist(),rows=rows)

if __name__=='__main__':
    results={'spinning':run(3),'no_cycles':run(0)}
    save('same_top.json',results)
    print('unchanged clusters, all 13^4 ordered lineups verified')
    print(results['spinning']['rows'][0],results['spinning']['rows'][-1])
