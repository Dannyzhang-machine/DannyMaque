"""Exact controls using all 24 deterministic threshold types that call the highest
card and never call the lowest. Not claimed to be equilibrium opponents."""
from kuhn_exact import *
from kuhn_mechanism import REPORT
import json
CUTOFFS=list(it.product(range(6),range(1,5)))
N=len(CUTOFFS)
def grid(bet_min):
    return np.array([[[100*int(c>=max(b,bet_min)),100*int(c>=a)] for c in range(5)]
                     for b,a in CUTOFFS],dtype='i8')
def ix(i,j,k):
    return (i*N+j)*N+k
def compact(base):
    # each unordered multiset accumulated over all six assignments
    out=np.empty((N,N,N,4,5,16),dtype='i8')
    for a,b,c in it.combinations_with_replacement(range(N),3):
        v=sum(base[ix(i,j,k)] for i,j,k in it.permutations((a,b,c)))
        for i,j,k in it.permutations((a,b,c)):out[i,j,k]=v
    return out
def summarize(d,groups):
    out={}
    for k,v in d.items():
        out[k]=dict(mean=v.mean(),max=v.max(),min=v.min(),positive=int((v>1.e-12).sum()),
                n=len(v),maximum_example=[CUTOFFS[int(i)] for i in groups[v.argmax()]])
    return out
def valuations(C,quads,low):
    # Each entry of C sums 6 assignments, including duplicates, already rotated.
    out=[]
    for group in np.array_split(quads,max(1,len(quads)//100)):
        h=sum(C[i,i,i] for i in group.T)*6
        d=sum(C[i,j,m] for i,j,m in it.combinations(group.T,3))*6
        r=sum(C[i,i,j] for i,j in it.permutations(group.T,2))*2
        z=h//3+2*(d//3)
        assert np.all(h%3==0) and np.all(d%3==0)
        den=DEN*6*24
        vu,vw,vr,vz=map(lambda a:br(a,low),(h,d,r,z))
        def val_revealed(u,v):
            twice=br(u,low)+br(v,low)-br(u+v,low)
            span=br(u-v,low)+br(v-u,low)
            assert np.all(twice>=0) and np.all(2*twice<=span)
            return twice/(2*den),span/den
        ih,gh=val_revealed(h,d)
        iz,gz=val_revealed(z,r)
        hd=sum(br(C[i,i,i],low) for i in group.T)*6-vu
        dd=sum(br(C[i,j,m],low) for i,j,m in it.combinations(group.T,3))*6-vw
        assert hd.min()>=0 and dd.min()>=0
        out.append(np.column_stack([ih,gh,iz,gz,hd/den,dd/den]))
    a=np.concatenate(out)
    return summarize(dict(zip(['J_HD','Gamma_HD','J_ZR','Gamma_ZR','V_H','V_D'],a.T)),quads)
def parity_eval(C,low):
    groups=np.array(list(it.combinations(range(N),2)))
    i,j=groups.T
    s=C[i,i,i]+3*C[i,j,j]
    t=C[j,j,j]+3*C[j,i,i]
    twice=br(s,low)+br(t,low)-br(s+t,low)
    den=DEN*6*4
    return summarize(dict(J=twice/(2*den)),groups)
def check_theorem(a):
    # Our focal policy checks when no one has bet, calls exactly with the maximum.
    p=np.array([[0,100*int(c==4)] for c in range(5)])
    v=(weights(p)*a).sum((-1,-2,-3))
    optimum=br(a,3)
    assert np.array_equal(optimum*10000,v)
    return dict(ordered_triples=len(v),max_gap=(optimum-v/10000).max()/DEN)
def main():
    groups=np.array(list(it.combinations(range(N),4)))
    stronger=np.array([k for k,(b,c) in enumerate(CUTOFFS) if b>=2 and c>=2])
    subset=groups[np.isin(groups,stronger).all(1)]
    out={}
    for o in [0,3]:
        co=coefficients('standard',grid(o))
        if o==3:
            out['dominance']=check_theorem(co[...,0])
        for k in [0,1]:
            c=compact(co[...,k])
            for f in [0,3]:
                label=f'opp{o}_focal{f}_{UTYPES[k]}'
                val=valuations(c,groups,f)
                out[label]=dict(all=val,subset=valuations(c,subset,f),parity=parity_eval(c,f))
                print(label,'J_HD J_ZR V_D, parity',[(z['positive'],round(z['mean'],7),round(z['max'],7))
                    for z in [val['J_HD'],val['J_ZR'],val['V_D'],out[label]['parity']['J']]],flush=True)
            del c
        del co
    (REPORT/'kuhn_grid.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
