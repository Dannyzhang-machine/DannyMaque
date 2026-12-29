"""Offline prediction metrics. All legal IDs included, predicted amounts evaluated on ron positives."""
from a1_decisions import d,G,B,W,pergame,averages,add,pairs,turns,export,LEVELS
from a1_reduce import A
import numpy as np
import sys,time

def metric(group,name,n,g,y,vals,transform=None):
    row=dict(group=group,metric=name,games=int(np.unique(g).size),positions=n,n=len(g),
             positives=int(np.count_nonzero(y)),prevalence=np.mean(y>0))
    if not isinstance(vals,list):vals=averages(g,[vals[:,k] for k in range(3)])
    if transform: vals=[transform(item) for item in vals]
    for k,code in enumerate(LEVELS):add(row,code,vals[k])
    for i,j in pairs:add(row,LEVELS[i]+'->'+LEVELS[j],vals[j]-vals[i])
    return row

def ap(y,s):
    if not np.any(y):return np.nan
    order=np.argsort(s,kind='stable')[::-1]
    v=s[order]
    ends=np.r_[np.where(v[1:]!=v[:-1])[0],len(v)-1]
    cnt=y[order].cumsum(dtype='i8')[ends]
    return float(np.sum(np.diff(cnt,prepend=0)*(cnt/(ends+1)))/cnt[-1])

def ap_sample(g,y,s):
    # Exact step-PR point estimate, fast paired resamples via bounded log-probability bins.
    val=ap(y,s)
    if not np.isfinite(val):return np.full(B+1,np.nan),np.nan
    K=768
    idx=np.minimum((-np.log(np.maximum(s,1.e-16))*(K/14)).astype(np.int32),K-1)
    code=g.astype(np.int32)*K+idx
    cg=np.bincount(code,minlength=G*K).reshape(G,K)
    cp=np.bincount(code[y],minlength=G*K).reshape(G,K)
    ok=cg.sum(0)>0
    joint=np.hstack([cg[:,ok],cp[:,ok]]).astype('f')
    w=np.vstack([np.ones(G,np.float32),W.astype('f')])
    cnt,hit=np.split(w@joint,2,axis=1)
    pos=hit.sum(1,dtype='d')
    area=(hit*(hit.cumsum(1,dtype='d')/np.maximum(1,cnt.cumsum(1,dtype='d')))).sum(1)
    b=np.divide(area,pos,out=np.full_like(pos,np.nan),where=pos>0)
    return b-b[0]+val,float(b[0]-val)

def ap_row(group,name,n,g,y,p,boot):
    if boot:
        zz=[ap_sample(g,y,p[:,k]) for k in range(3)]
        r=metric(group,name,n,g,y,[a[0] for a in zz])
        r['bincheck']=max(abs(a[1]) for a in zz)
    else:
        r=dict(group=group,metric=name,games=len(np.unique(g)),positions=n,n=len(g),
               positives=int(y.sum()),prevalence=y.mean())
        for k,code in enumerate(LEVELS):r[code]=ap(y,p[:,k])
        for i,j in pairs:r[LEVELS[i]+'->'+LEVELS[j]]=r[LEVELS[j]]-r[LEVELS[i]]
    return r

def calibration(group,name,g,y,p):
    edges={'ron':[0,.0001,.0005,.001,.002,.005,.01,.02,.05,.1,.2,1.01],
           'payment':[0,2000,3000,4000,5000,6000,8000,10000,16000,1.e6],
           'risk':[0,1,5,10,25,50,100,200,400,800,1600,3200,1.e6]}[name]
    for k,model in enumerate(LEVELS):
        codes=np.searchsorted(edges,p[:,k],side='right')-1
        counts=np.bincount(codes,minlength=len(edges)-1)
        pred=np.bincount(codes,weights=p[:,k],minlength=len(edges)-1)
        seen=np.bincount(codes,weights=y,minlength=len(edges)-1)
        assert counts.sum()==len(g)
        for b,n in enumerate(counts):
            if n:
                yield dict(group=group,metric=name,model=model,left=edges[b],right=edges[b+1],
                           n=int(n),estimate=pred[b]/n,observed=seen[b]/n,error=(pred[b]-seen[b])/n)
        yield dict(group=group,metric=name,model=model,left='all',right='all',n=len(g),
                   estimate=pred.sum()/len(g),observed=seen.sum()/len(g),error=(pred.sum()-seen.sum())/len(g),
                   ece=np.abs(pred-seen).sum()/len(g))

def grps():
    for name,z in turns(d.t):yield name,z,None
    for name,z in [('declared',d.ri),('undeclared',~d.ri),('closed',d.op==0),('one_open',d.op==1),('two_open',d.op>=2)]:
        yield name,z.any(1),z
    for name,z in [('any_riichi',d.ri.any(1)),('quiet',~d.ri.any(1)),('ready',d.sh==0),('one_away',d.sh==1),
                   ('two_plus',d.sh>=2),('points',~d.fb),('fallback',d.fb),('background',~d.selected[d.game]),
                   ('selected',d.selected[d.game])]:
        yield name,z,None

def main():
    which=sys.argv[1]
    rows=[];cal=[];begin=time.time()
    for ix,(group,mask,condition) in enumerate(grps()):
        if (which=='base')!=(ix<4):continue
        if which=='turn' and not group.startswith('t'):continue
        if which=='group' and group.startswith('t') and group[1:].isdigit():continue
        if which=='turn' and not group[1:].isdigit():continue
        n=int(mask.sum())
        s=condition if condition is not None else np.broadcast_to(mask[:,None],d.ten.shape)
        g=d.game[np.nonzero(s)[0]]
        y=d.ten[s];p=np.clip(d.tp[s].astype('d'),1.e-7,1-1.e-7)
        rows.append(metric(group,'tenpai_nll',n,g,y,-np.where(y[:,None],np.log(p),np.log1p(-p))))
        rows.append(metric(group,'tenpai_brier',n,g,y,(p-y[:,None])**2))
        sel=mask[d.position]
        if condition is None:
            g=d.game[d.position[sel]];y=d.real[sel].astype('d');p=d.est[sel].astype('d')
            rows.append(metric(group,'risk_mse',n,g,y,(p-y[:,None])**2))
            rows.append(metric(group,'risk_bias',n,g,y,p-y[:,None]))
            cal.extend(calibration(group,'risk',g,y,p))
        else:
            sel=condition[d.position]
        def get(arr):
            z=arr[sel]
            return z.reshape(-1,3) if arr.ndim==3 else z.reshape(-1)
        if condition is None:g=np.repeat(d.game[d.position[sel]],3)
        else:g=d.game[d.position[np.nonzero(sel)[0]]]
        pay=get(d.payment); y=pay>0; safe=get(d.safe); w=get(d.wt)
        assert not np.any(y&safe)
        p=get(d.rp)
        boot=ix<4 or condition is not None
        for name,z,pred in [('wait_ap',w,get(d.wp)),('ron_ap',y,p)]:
            rows.append(ap_row(group,name,n,g,z,pred,boot))
        rows.append(ap_row(group,'ron_nonsafe_ap',n,g[~safe],y[~safe],p[~safe],boot))
        rows.append(metric(group,'ron_brier',n,g,y,(p-y[:,None])**2))
        cal.extend(calibration(group,'ron',g,y,p))
        v=get(d.vp)[y].astype('d');g=g[y];y=pay[y]
        if len(g):
            rows.append(metric(group,'payment_mae',n,g,y,np.abs(v-y[:,None])))
            rows.append(metric(group,'payment_rmse',n,g,y,(v-y[:,None])**2,np.sqrt))
            rows.append(metric(group,'payment_bias',n,g,y,v-y[:,None]))
            cal.extend(calibration(group,'payment',g,y,v))
        print(group,n,len(g),round(time.time()-begin,1),flush=True)
        export('forecast_'+which,rows);export('calibration_'+which,cal)
    print('complete',which)
if __name__=='__main__':main()
