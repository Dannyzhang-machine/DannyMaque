"""Check whether adding independent effects suffices; match-level OOF scores."""
from value_eval import *
def groups_for(u,train,n):
    edges=np.unique(np.quantile(u[train],np.arange(1,n)/n))
    return np.searchsorted(edges,u)
def estimate(code,v,m):
    weights=np.bincount(code[m],weights=v[m],minlength=code.max()+1)
    size=np.bincount(code[m],minlength=code.max()+1)
    return weights[code]/size[code].clip(min=1)
def test():
    summaries={}
    file=np.load(V/'estimates.npz')
    score=file['pred'];s=file['s']
    assert np.array_equal(f,file['fold'])
    additive=np.empty_like(score);power=np.empty_like(score)
    revision=d.R0-d.R1
    rel=np.abs(revision[:,1]-revision[:,0])
    sur=np.empty_like(score);unc=np.empty_like(score)
    for k in range(5):
        m=f!=k;v=~m
        theta=nls(r,p,gap,y,m)
        z=p*theta[2]+(1-theta[2])*r
        assert np.allclose(z[v],s[v])
        x1=groups_for(z,m,20);x2=groups_for(gap,m,20)
        h2=np.zeros_like(z)
        for _ in range(20):
            h1=estimate(x1,y-h2,m)
            h2=estimate(x2,y-h1,m)
        additive[v]=(h1+h2)[v]
        # Probability-free check: can the scale anticipate an update to relative risk?
        slope=z[m]@rel[m]/(z[m]@z[m])
        unc[v]=slope*z[v]
        # Nonparametric curve estimates each stratum using sum of paired changes/sum of s.
        codes=groups_for(gap/z,m,18)
        sur[v]=(estimate(codes,y,m)/estimate(codes,z,m)*z)[v]
    n=boot(f>=0);total=boot(y)
    cut=score>=np.quantile(score,.9)
    for name,z in [('additive',additive),('smooth',sur)]:
        top=z>=np.quantile(z,.9)
        summaries[name]={'extraMSE':ci(boot((score-z)*(2*y-score-z))/n),'selected':top.sum().item(),'share':ci(boot(y*top)/total)}
    summaries['revision']={'slope':ci(boot(s*rel)/boot(s*s)),'correlation':np.corrcoef(s,rel)[0,1].item(),
         'mean':float(rel.mean()),'oofR2':ci(1-boot((unc-rel)**2)/boot((rel-rel.mean())**2))}
    gain=ci(boot(y*cut)/total)
    assert abs(gain[0]-.78231528)<1e-6
    summaries['switches']={'all':int((d.move!=0).sum()),'top':int(((d.move!=0)&cut).sum()),
                         'share':ci(boot(cut&(d.move!=0))/boot(d.move!=0))}
    print(summaries)
    (V/'additional.json').write_text(json.dumps(summaries,indent=2))
if __name__=='__main__':test()
