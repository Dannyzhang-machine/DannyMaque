"""Independent small enumerations of the roster and response calculations."""
from response_checks import *
from fractions import Fraction as F

def brute(seq):
    def replies(key,t):
        fixed=[]
        for i,x in enumerate(t):
            action=int(key[3+4*i+x])
            if action!=45:fixed.append((i,action))
        return tuple(fixed)
    def resolved(a):
        winners=tuple(pair for pair in a if pair[1]==43)
        calls=tuple(pair for pair in a if pair[1] in [41,42])
        return winners or calls or a
    plans=[o for o in ORD if len(set(o))==1]
    mixed=list(it.permutations(range(4),3))
    partial=[o for o in ORD if len(set(o))==2]
    views=[{},{}]
    for t in ORD:
        out=tuple(replies(k,t) for k in seq)
        views[0][t]=out
        views[1][t]=tuple(map(resolved,out))
    def norm(a,b,d):
        p=Counter(d[t] for t in a)
        q=Counter(d[t] for t in b)
        assert len(a)==len(b)
        return sum((p-q).values())
    return [y for v in views for y in [norm(plans*6,mixed,v),norm(plans*3+mixed,partial,v)]]

def tests():
    rng=np.random.default_rng(123)
    def sample():
        chi=rng.integers(0,8)
        p=int(rng.integers(3))
        m=[int(chi),0,0]
        m[p]|=int(rng.choice([0,8,24]))
        a=[]
        for j in range(3):
            if rng.random()<.13:m[j]|=32
            legal=[b+38 for b in range(6) if m[j]&(1<<b)]+[45]
            a.extend(rng.choice(legal,4).tolist())
        return bytes(m+a)
    for k in [1,3,7,23]:
        for _ in range(150):
            seq=[sample() for i in range(k)]
            raw=[answer(q) for q in seq]
            val=group(raw)
            np.testing.assert_array_equal(val[9:13],brute(seq))
            if k==1:np.testing.assert_array_equal(val, np.r_[raw[0][3][:17],[0,0,0]])
    # H always pairs equal actions, D pairs types without replacement. A positive
    # covariance increases successful chi under D by exactly 1/3 per opportunity.
    template=bytes([1,8,0,38,38,45,45,41,41,45,45,45,45,45,45])
    assert F(int(answer(template)[3][17]),24)==F(1,3)
    negative=bytes([1,8,0,38,38,45,45,45,45,41,41,45,45,45,45])
    assert F(int(answer(negative)[3][17]),24)==-F(1,3)
    # Two probes per seat reveal all four labels. No individual probe is sensitive
    # to the roster law, yet when joined, the response sequences are disjoint.
    seq=[]
    for j in range(3):
        for bit in [1,2]:
            masks=[0]*3
            masks[j]=8
            a=[45]*12
            a[4*j:4*j+4]=[41 if v&bit else 45 for v in range(4)]
            q=bytes(masks+a)
            assert not answer(q)[3][9:13].any()
            seq.append(answer(q))
    np.testing.assert_array_equal(group(seq)[9:13],[24,36,24,36])
    x=np.array([list(bytes([h,actor])+sample()) for h in range(8) for actor in range(4)
          for _ in range(8)],dtype=np.uint8)
    a,c,h=game(x)
    assert a[0,0]==len(x) and a[5,0]==8*4 and a[7,0]==4
    print('600 random sequences checked against separate exact enumeration, directional effects and spanning tests OK')
if __name__=='__main__':tests()
