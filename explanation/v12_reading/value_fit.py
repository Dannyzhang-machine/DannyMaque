"""One global response to the initial risk and choice margin, trained on raw net gain."""
from value_surface import read,state,partition,V,np
from scipy.optimize import minimize
def nls(r,p,g,y,m,fixed=None):
    # minimize mean squared error using analytical derivatives
    def evaluate(par):
        a,b,w=par
        s=np.maximum(r+(p-r)*w,1e-9)
        x=np.minimum(g/s,1000)
        e=np.exp(-b*x)
        f=a*s*e
        h=(f-y)*m
        val=((f-2*y)*f)@m/m.sum()
        grad=np.array([h@(s*e),-h@(x*f),h@(a*e*(1+b*x)*(p-r))])*2/m.sum()
        return val,grad
    w=(0,1) if fixed is None else (fixed,fixed)
    res=minimize(evaluate,[.25,2.,.5],method='L-BFGS-B',jac=True,bounds=[(.0001,2.),(.1,10.),w],options={'ftol':1e-11})
    if not res.success:print('fit warning',res.message)
    return res.x
def model(r,p,g,param):
    a,b,w=param;s=np.maximum(r*(1-w)+p*w,1e-9)
    return a*s*np.exp(-b*g/s)
def bench():
    d=read();r,p,h,q=state(d);f=partition(d)
    m=f>0
    for w in [None,0,.5,1]:
        theta=nls(r,p,h[:,0],d.y,m,w)
        pred=model(r,p,h[:,0],theta)
        v=d.y[m];x=pred[m]
        print(w,theta,'gain in MSE',2*x@v/len(x)-(x@x)/len(x)-v.mean()**2,'mean',x.mean())
    print('fit on q',nls(r,p,h[:,0],q,m))
if __name__=='__main__':bench()
