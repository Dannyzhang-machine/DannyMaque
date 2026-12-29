"""Independent verification on a known conflict and randomly generated legal slots."""
from discard_analysis import game,totals,COLS,OFF,MEAS,SCALE
from test_response import brute
from response_checks import answer,K
import numpy as np

def check():
    rng=np.random.default_rng(10)
    totals_in=[]
    for i in range(200):
        # In this family no one can ron. Vary the number of opportunities and the
        # chi and pon/open-kan proposals independently over the four opponent types.
        m=int(rng.integers(0,10))
        data=[]
        values=[]
        for j in range(m):
            row=[7,24,0]+rng.choice([38,39,40,45],4).tolist()+rng.choice([41,42,45],4).tolist()+[45]*4
            data.append([0,-1]+row)
            vals=brute([bytes(row)])
            values.append(vals)
            assert 2*vals[2]<=vals[0]
        a=np.array([[0,0,11,m,m,-1]],dtype=np.int16)
        b=np.array(data,dtype=np.int16).reshape(-1,17)
        u=game(a,b,np.zeros((1,17),np.uint8),[0,0])
        top=np.sort(np.vstack([np.zeros((2,4)),np.asarray(values).reshape(-1,4)]),axis=0)[-2:]
        np.testing.assert_array_equal(u[OFF:].reshape(4,len(MEAS))[:,3],top.sum(0))
        np.testing.assert_allclose(totals(u)[:,4],top.sum(0)/(4*SCALE))
        totals_in.append(u)
    # Two actions have opposite signed effects of size 1/3 and both are
    # optimal in one of the two regimes, so 1/6 is achievable.
    x=np.array([[0,0,2,2,2,-1]],np.int16)
    y=np.array([[0,-1,1,8,0,38,38,45,45,41,41,45,45,45,45,45,45],
                [0,-1,1,8,0,38,38,45,45,45,45,41,41,45,45,45,45]],np.int16)
    z=game(x,y,np.zeros((1,17),np.uint8),[0,0])
    np.testing.assert_allclose(totals(z)[2,4],1/6)
    gains=[]
    for j,event in enumerate(y):
        post=answer(event[2:].astype('u1').tobytes())[-1][1]
        reward=(post==1).astype(float)+(j==0)*((post>=4)&(post<=9))/3.
        gains.append([reward[K==1].mean(),reward[K==3].mean()])
    u=np.array(gains)
    np.testing.assert_allclose(u.max(0).mean()-u.mean(1).max(),1/6)
    print('200 menus and response priority bound verified')
if __name__=='__main__':check()
